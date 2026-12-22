use std::{
    fs::File,
    io::{BufReader, ErrorKind, Read},
    sync::{Arc, Mutex, mpsc},
    thread,
};

use bullet_trainer::reader::DataReader;
use sfbinpack::ChunkReader;
pub use sfbinpack::{
    TrainingDataEntry,
    chess::{
        color::Color,
        r#move::{Move, MoveType},
        piecetype::PieceType,
    },
};

use crate::game::formats::bulletformat::ChessBoard;

pub fn read_chunk(reader: &mut impl Read, chunk: &mut Vec<u8>) -> bool {
    let mut header = [0u8; 8];
    match reader.read_exact(&mut header) {
        Ok(()) => {}
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => return false,
        Err(e) => panic!("{e}"),
    }
    assert_eq!(&header[..4], b"BINP", "invalid binpack chunk");
    chunk.resize(u32::from_le_bytes(header[4..].try_into().unwrap()) as usize, 0);
    reader.read_exact(chunk).unwrap();
    true
}

use super::rng::seeded_rng;

fn convert_to_bulletformat(entry: &TrainingDataEntry) -> ChessBoard {
    let mut bbs = [0; 8];

    let stm = usize::from(entry.pos.side_to_move().ordinal());
    let pc_bb =
        |pt| entry.pos.pieces_bb_color(Color::Black, pt).bits() | entry.pos.pieces_bb_color(Color::White, pt).bits();

    bbs[0] = entry.pos.pieces_bb(Color::White).bits();
    bbs[1] = entry.pos.pieces_bb(Color::Black).bits();
    bbs[2] = pc_bb(PieceType::Pawn);
    bbs[3] = pc_bb(PieceType::Knight);
    bbs[4] = pc_bb(PieceType::Bishop);
    bbs[5] = pc_bb(PieceType::Rook);
    bbs[6] = pc_bb(PieceType::Queen);
    bbs[7] = pc_bb(PieceType::King);

    let mut score = entry.score;
    let mut result = f32::from(1 + entry.result) / 2.0;

    if stm > 0 {
        score = -score;
        result = 1.0 - result;
    }

    ChessBoard::from_raw(bbs, stm, score, result).expect("Binpack must be malformed!")
}

#[derive(Clone)]
pub struct SfBinpackLoader<T: Fn(&TrainingDataEntry) -> bool> {
    file_paths: Vec<String>,
    buffer_size: usize,
    threads: usize,
    filter: T,
}

impl<T: Fn(&TrainingDataEntry) -> bool> SfBinpackLoader<T> {
    pub fn new(path: &str, buffer_size_mb: usize, threads: usize, filter: T) -> Self {
        Self::new_concat_multiple(&[path], buffer_size_mb, threads, filter)
    }

    pub fn new_concat_multiple(paths: &[&str], buffer_size_mb: usize, threads: usize, filter: T) -> Self {
        Self {
            file_paths: paths.iter().map(|x| x.to_string()).collect(),
            buffer_size: buffer_size_mb * 1024 * 1024 / std::mem::size_of::<ChessBoard>() / 2,
            threads: threads.max(1),
            filter,
        }
    }
}

impl<T> DataReader<ChessBoard> for SfBinpackLoader<T>
where
    T: Fn(&TrainingDataEntry) -> bool + Clone + Send + Sync + 'static,
{
    // Pipeline: one reader thread -> `threads` decoders pulling chunks from a shared queue ->
    // one filler (memcpy) -> SHUFFLE_WORKERS shufflers -> caller. Every stage stops when the
    // next one hangs up, so returning from `read_chunks` tears the whole pipeline down.
    fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, _: usize, mut f: F) {
        const SHUFFLE_WORKERS: usize = 3;

        let file_paths = self.file_paths.clone();
        let buffer_size = self.buffer_size;
        let threads = self.threads;

        let (chunk_sender, chunk_receiver) = mpsc::sync_channel::<Vec<u8>>(4 * threads);
        let (decoded_sender, decoded_receiver) = mpsc::sync_channel::<Vec<ChessBoard>>(2 * threads);
        let (full_sender, full_receiver) = mpsc::sync_channel::<Vec<ChessBoard>>(0);
        let (buffer_sender, buffer_receiver) = mpsc::sync_channel::<Vec<ChessBoard>>(0);

        thread::spawn(move || {
            loop {
                for file_path in &file_paths {
                    let mut reader = BufReader::with_capacity(1 << 22, File::open(file_path.as_str()).unwrap());
                    let mut chunk = Vec::new();

                    while read_chunk(&mut reader, &mut chunk) {
                        if chunk_sender.send(std::mem::take(&mut chunk)).is_err() {
                            return;
                        }
                    }
                }
            }
        });

        let chunk_receiver = Arc::new(Mutex::new(chunk_receiver));
        for _ in 0..threads {
            let chunk_receiver = chunk_receiver.clone();
            let decoded_sender = decoded_sender.clone();
            let filter = self.filter.clone();

            thread::spawn(move || {
                loop {
                    let next = chunk_receiver.lock().unwrap().recv();
                    let Ok(chunk) = next else { return };

                    let mut buffer = Vec::new();
                    let mut reader = ChunkReader::default();
                    while reader.has_next(&chunk) {
                        let entry = reader.next(&chunk);
                        if filter(&entry) {
                            buffer.push(convert_to_bulletformat(&entry));
                        }
                    }

                    if decoded_sender.send(buffer).is_err() {
                        return;
                    }
                }
            });
        }
        drop(decoded_sender);

        thread::spawn(move || {
            let mut shuffle_buffer = Vec::with_capacity(buffer_size);

            while let Ok(decoded) = decoded_receiver.recv() {
                let mut rest = decoded.as_slice();

                while !rest.is_empty() {
                    let take = rest.len().min(buffer_size - shuffle_buffer.len());
                    shuffle_buffer.extend_from_slice(&rest[..take]);
                    rest = &rest[take..];

                    if shuffle_buffer.len() == buffer_size {
                        let full = std::mem::replace(&mut shuffle_buffer, Vec::with_capacity(buffer_size));
                        if full_sender.send(full).is_err() {
                            return;
                        }
                    }
                }
            }
        });

        let full_receiver = Arc::new(Mutex::new(full_receiver));
        for _ in 0..SHUFFLE_WORKERS {
            let full_receiver = full_receiver.clone();
            let buffer_sender = buffer_sender.clone();

            thread::spawn(move || {
                loop {
                    let next = full_receiver.lock().unwrap().recv();
                    let Ok(mut shuffle_buffer) = next else { return };
                    shuffle(&mut shuffle_buffer);
                    if buffer_sender.send(shuffle_buffer).is_err() {
                        return;
                    }
                }
            });
        }
        drop(buffer_sender);

        while let Ok(shuffle_buffer) = buffer_receiver.recv() {
            if f(&shuffle_buffer) {
                break;
            }
        }
    }
}

fn shuffle(data: &mut [ChessBoard]) {
    let mut rng = seeded_rng();

    for i in (0..data.len()).rev() {
        let idx = rng.rand_range(0..i as u64 + 1) as usize;
        data.swap(idx, i);
    }
}
