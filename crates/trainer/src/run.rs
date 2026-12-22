mod dataloader;
pub mod events;
pub mod logger;
mod schedule;

pub use dataloader::{DataLoader, DataLoadingError, HostPool, PreparedBatchHost};
pub use events::TrainingEvent;
pub use schedule::{Step, TrainingSchedule, TrainingSteps};

use std::{collections::BTreeMap, sync::mpsc, thread, time::Instant};

use bullet_compiler::{
    model::Layout,
    tensor::{DType, IRTrace, TValue},
};
use bullet_gpu::{
    buffer::{Buffer, PinnedBuffer, SyncOnValue},
    function::Function,
    runtime::{self, Device, Event, Gpu, Graph},
};

use crate::{
    model::TensorMap,
    optimiser::{Optimiser, OptimiserState},
};

#[cfg(not(any(feature = "cuda", feature = "rocm")))]
pub type DefaultDevice = Device<runtime::mock::MockGpu>;

#[cfg(feature = "cuda")]
pub type DefaultDevice = Device<runtime::cuda::Cuda>;

#[cfg(all(feature = "rocm", not(feature = "cuda")))]
pub type DefaultDevice = Device<runtime::rocm::ROCm>;

#[derive(Debug)]
pub enum TrainingError<G: Gpu> {
    DataLoadingError(DataLoadingError),
    GradientCalculationError(G::Error),
    OptimiserUpdateError(G::Error),
    Unexpected(G::Error),
    CompilingBackwards(IRTrace),
    IoError,
    InvalidSchedule,
}

impl<G: Gpu> From<DataLoadingError> for TrainingError<G> {
    fn from(value: DataLoadingError) -> Self {
        Self::DataLoadingError(value)
    }
}

/// A step queued on the device that has not been reported yet.
struct InFlight {
    step: Step,
    learning_rate: f32,
    slot: usize,
}

pub fn measure_max_cpu_throughput(dataloader: impl DataLoader, steps: TrainingSteps) -> Result<(), DataLoadingError> {
    let timer = Instant::now();
    logger::clear_colours();
    println!("{}", logger::ansi("Measuring CPU Throughput", "34;1"));

    let sb_cnt = steps.batches_per_superbatch * steps.batch_size;

    let mut sb_timer = Instant::now();
    let mut step = Step::from(steps);

    // Batches are never sent to a device, so there is no need for real pinned memory
    let device = Device::<runtime::mock::MockGpu>::new(0).map_err(DataLoadingError::Message)?;
    let pool = HostPool::new(device);

    dataloader.map_batches(&pool, step, steps.batch_size, |_| {
        if step.batch() == steps.batches_per_superbatch - 1 {
            let sb = step.superbatch();
            let total_time = timer.elapsed().as_secs_f32();
            let sb_time = sb_timer.elapsed().as_secs_f32();
            logger::report_superbatch_throughput(sb, sb_time, total_time, sb_cnt);
            logger::report_time_left(steps, sb, total_time);

            sb_timer = Instant::now();
        }

        step.step();
        step.finished()
    })?;

    Ok(())
}

pub fn train<G: Gpu, O: OptimiserState<G>>(
    optimiser: &mut Optimiser<G, O>,
    schedule: TrainingSchedule,
    dataloader: impl DataLoader,
    batch_callback: impl FnMut(&mut Optimiser<G, O>, Step, f32),
    superbatch_callback: impl FnMut(&mut Optimiser<G, O>, Step),
) -> Result<(), TrainingError<G>> {
    let mut console = logger::ConsoleObserver::new(schedule.steps, schedule.log_rate);

    train_with_observer(optimiser, schedule, dataloader, batch_callback, superbatch_callback, &mut |event| {
        console.on_event(event);
    })
}

pub fn train_with_observer<G: Gpu, O: OptimiserState<G>>(
    optimiser: &mut Optimiser<G, O>,
    schedule: TrainingSchedule,
    dataloader: impl DataLoader,
    mut batch_callback: impl FnMut(&mut Optimiser<G, O>, Step, f32),
    mut superbatch_callback: impl FnMut(&mut Optimiser<G, O>, Step),
    observer: &mut (impl FnMut(&TrainingEvent) + ?Sized),
) -> Result<(), TrainingError<G>> {
    let timer = Instant::now();
    let device = optimiser.device();
    let props = device.props();

    let steps = schedule.steps;

    if steps.batch_size == 0
        || steps.batches_per_superbatch == 0
        || steps.start_superbatch == 0
        || steps.start_superbatch > steps.end_superbatch
        || steps.end_superbatch == usize::MAX
        || steps
            .end_superbatch
            .checked_mul(steps.batches_per_superbatch)
            .and_then(|batches| batches.checked_mul(steps.batch_size))
            .is_none()
    {
        return Err(TrainingError::InvalidSchedule);
    }

    observer(&TrainingEvent::RunStarted {
        steps,
        device_name: props.name().to_owned(),
        device_arch: props.arch().map(str::to_owned),
    });

    let (sender, receiver) = mpsc::sync_channel::<PreparedBatchHost<G>>(32);

    let pool = HostPool::new(device.clone());
    let dataloader = thread::spawn(move || {
        let mut step = Step::from(steps);

        dataloader.map_batches(&pool, step, steps.batch_size, |batch| {
            if sender.send(batch).is_err() {
                return true;
            }

            step.step();
            step.finished()
        })
    });

    let defn = optimiser.definition();
    let (func, gmap, norms) = defn
        .lower_backward(&Default::default(), steps.batch_size, schedule.track_grad_norms, false)
        .map_err(TrainingError::CompilingBackwards)?;
    let map = func.map();
    let mut backwards = Function::new(device.clone(), func.ir().clone()).map_err(TrainingError::CompilingBackwards)?;
    backwards.prealloc().map_err(TrainingError::Unexpected)?;

    let mut tensor_map = BTreeMap::new();

    let mut gradients = BTreeMap::new();
    for (mid, (name, _)) in defn.ir().weights() {
        let tid = *map.get(mid).unwrap();
        let gid = *gmap.get(mid).unwrap();

        let ty = defn.ir().node(*mid).ty();
        let Layout::Dense(dtype) = ty.layout() else { unreachable!() };
        let size = ty.shape().size();
        let grad = Buffer::zeroed(&device, dtype, size).map_err(TrainingError::Unexpected)?;

        tensor_map.insert(tid, optimiser.weights().get(name).unwrap().clone());
        tensor_map.insert(gid, grad.clone());

        gradients.insert(name.clone(), grad);
    }

    // squared gradient norms
    let norms = if let Some(norms) = norms {
        let buf = Buffer::zeroed(&device, DType::F32, norms.names.len()).map_err(TrainingError::Unexpected)?;
        tensor_map.insert(norms.acc, buf.clone());
        Some((norms.names, buf))
    } else {
        None
    };

    let tgf = TValue::F32(vec![1.0 / steps.batch_size as f32]);
    let tgf = Buffer::from_host(&device, &tgf).map_err(TrainingError::Unexpected)?;
    let tlr = Buffer::from_host(&device, &TValue::F32(vec![0.0])).map_err(TrainingError::Unexpected)?;
    let loss = Buffer::from_host(&device, &TValue::F32(vec![0.0])).map_err(TrainingError::Unexpected)?;

    tensor_map.insert(*map.get(&defn.loss().unwrap()).unwrap(), loss.clone());

    let first_batch = match receiver.recv() {
        Ok(batch) => batch,
        Err(_) => {
            dataloader.join().map_err(|_| DataLoadingError::Message("Data loader panicked".into()))??;

            return Err(DataLoadingError::NoBatchesReceived.into());
        }
    };

    let batch_on_device = first_batch.to_device(&device).map_err(TrainingError::Unexpected)?;
    let next_on_device = batch_on_device
        .iter()
        .map(|(id, tensor)| {
            let buf = Buffer::zeroed(&device, tensor.dtype(), tensor.size());
            (id.clone(), buf.unwrap())
        })
        .collect();

    let mut input_names = BTreeMap::new();
    for (mid, name) in defn.ir().inputs() {
        let tid = *map.get(mid).unwrap();

        input_names.insert(tid, name.clone());
        tensor_map.insert(tid, batch_on_device.get(name).unwrap().clone());
    }

    let unexpected = TrainingError::Unexpected;

    // Steps are pipelined: step n + 1 is queued on `compute_stream` before step n is
    // reported, so the device never waits for the host between steps. Everything a step
    // does to the model runs in order on `compute_stream`; per-step resources come in
    // pairs indexed by `slot`, and events order the other streams against it:
    // - the next batch is copied on `copy_stream`, into the batch buffers of the step
    //   before, once that step is `done`, and the step waits for it to be `copied`
    // - each step copies its loss (and gradient norms) aside, which `readback_stream`
    //   brings to the host once the step is `done`, without waiting for the next one
    // A superbatch's last step is reported before the next step is queued, so that
    // `superbatch_callback` sees the weights as they were at the end of the superbatch.
    // Additional optimiser updates may queue work on streams of their own, so with any
    // of those every step is reported before the next one is queued.
    let pipelined = !optimiser.has_additional_updates();

    let copy_stream = device.new_stream().map_err(unexpected)?;
    let compute_stream = device.new_stream().map_err(unexpected)?;
    let readback_stream = device.new_stream().map_err(unexpected)?;

    let pair = || [Event::new(device.clone()), Event::new(device.clone())];
    let [done0, done1] = pair();
    let done = [done0.map_err(unexpected)?, done1.map_err(unexpected)?];
    let [copied0, copied1] = pair();
    let copied = [copied0.map_err(unexpected)?, copied1.map_err(unexpected)?];

    // start recorded, so the first waits on each are no-ops
    for (done, copied) in done.iter().zip(&copied) {
        compute_stream.record(done).map_err(unexpected)?;
        copy_stream.record(copied).map_err(unexpected)?;
    }

    let zeroed = |size| Buffer::zeroed(&device, DType::F32, size).map_err(unexpected);
    let loss_aside = [zeroed(1)?, zeroed(1)?];
    let norms_aside = match &norms {
        Some((_, buf)) => Some([zeroed(buf.size())?, zeroed(buf.size())?]),
        None => None,
    };

    let batches_on_device: [TensorMap<G>; 2] = [batch_on_device, next_on_device];
    let mut batches_on_host: [Option<PreparedBatchHost<G>>; 2] = [None, None];
    // pinned: a copy from pageable memory would block the host until the stream reaches it, i.e.
    // until the step before is done, leaving the device idle while the next step gets queued
    let lr_pinned = || PinnedBuffer::from_host(&device, &TValue::F32(vec![0.0])).map_err(unexpected);
    let mut lr_on_host = [lr_pinned()?, lr_pinned()?];

    let lr = schedule.lr_schedule;
    let mut batch_queued = true;
    let mut step = Step::from(steps);
    let mut superbatch_timer = Instant::now();
    let mut running_loss = 0.0;
    let mut slot = 0;
    let mut in_flight: Option<InFlight> = None;

    // The work of a step only differs by the batch buffers of its slot, so
    // after each slot has run once normally, its next step is captured into a graph that every
    // later step of the slot replays in one launch, saving the gaps between the kernel launches
    // (`BULLET_CUDA_GRAPH=0` turns it off)
    let use_graphs = pipelined && std::env::var("BULLET_CUDA_GRAPH").map_or(true, |v| v != "0");
    let mut graphs: [Option<Graph<G>>; 2] = [None, None];
    let mut warmed = [false; 2];

    // Waits for a queued step to finish, then reports it and runs the callbacks.
    macro_rules! report {
        ($queued:expr) => {{
            let InFlight { step, learning_rate, slot } = $queued;

            readback_stream.wait(&done[slot]).map_err(unexpected)?;

            let TValue::F32(loss) = loss_aside[slot]
                .to_host_async(&readback_stream)
                .map(SyncOnValue::value)
                .map_err(unexpected)?
                .map_err(unexpected)?
            else {
                panic!()
            };
            let [loss] = loss[..] else { panic!() };
            let error = loss / steps.batch_size as f32;

            running_loss += error;

            let grad_norm = if let (Some((names, _)), Some(aside)) = (&norms, &norms_aside) {
                let TValue::F32(sqnorms) = aside[slot]
                    .to_host_async(&readback_stream)
                    .map(SyncOnValue::value)
                    .map_err(unexpected)?
                    .map_err(unexpected)?
                else {
                    panic!()
                };

                let norms = sqnorms.iter().map(|sq| sq.sqrt() / steps.batch_size as f32);
                Some(names.iter().cloned().zip(norms).collect())
            } else {
                None
            };

            observer(&TrainingEvent::BatchCompleted {
                step,
                loss: error,
                learning_rate,
                elapsed: timer.elapsed(),
                superbatch_elapsed: superbatch_timer.elapsed(),
                grad_norm,
            });

            batch_callback(optimiser, step, error);

            if step.batch() == step.batches_per_superbatch() - 1 {
                let error = running_loss / steps.batches_per_superbatch as f32;
                running_loss = 0.0;

                observer(&TrainingEvent::SuperbatchCompleted {
                    step,
                    loss: error,
                    elapsed: timer.elapsed(),
                    superbatch_elapsed: superbatch_timer.elapsed(),
                });

                superbatch_callback(optimiser, step);

                superbatch_timer = Instant::now();
            }
        }};
    }

    observer(&TrainingEvent::TrainingReady { setup_time: timer.elapsed() });

    while batch_queued {
        if step.finished() {
            return Err(TrainingError::DataLoadingError(DataLoadingError::TooManyBatchesReceived));
        }

        let learning_rate = lr(step);
        lr_on_host[slot].as_mut_slice::<f32>().unwrap()[0] = learning_rate;

        // SAFETY: every buffer is released as soon as its work is queued. Work on the
        // model is ordered by `compute_stream`, and the batch buffers and set-aside
        // values by the events, as described above. The host values copied from live in
        // `lr_on_host` and `batches_on_host` until their slot comes round again, after the
        // step that used them is done.
        unsafe {
            compute_stream.wait(&copied[slot]).map_err(unexpected)?;

            tlr.copy_from_pinned_async(&compute_stream, &lr_on_host[slot]).map_err(unexpected)?.release_unsynced();

            if let Some(graph) = &graphs[slot] {
                compute_stream.launch_graph(graph).map_err(unexpected)?;
            } else {
                let capture = use_graphs && warmed[slot] && compute_stream.begin_capture().map_err(unexpected)?;

                backwards
                    .execute(compute_stream.clone(), &tensor_map)
                    .map_err(TrainingError::GradientCalculationError)?
                    .release_unsynced();

                optimiser
                    .update(&compute_stream, tgf.clone(), tlr.clone(), &gradients)
                    .map_err(TrainingError::OptimiserUpdateError)?
                    .release_unsynced();

                loss_aside[slot].copy_from_async(&compute_stream, &loss).map_err(unexpected)?.release_unsynced();

                if let (Some((_, buf)), Some(aside)) = (&norms, &norms_aside) {
                    aside[slot].copy_from_async(&compute_stream, buf).map_err(unexpected)?.release_unsynced();
                }

                if capture {
                    let graph = compute_stream.end_capture().map_err(unexpected)?;
                    compute_stream.launch_graph(&graph).map_err(unexpected)?;
                    graphs[slot] = Some(graph);
                }

                warmed[slot] = true;
            }

            compute_stream.record(&done[slot]).map_err(unexpected)?;
        }

        // the previous step is done after this, so its batch buffers are free
        if let Some(queued) = in_flight.take() {
            report!(queued);
        }

        let queued = InFlight { step, learning_rate, slot };
        let next = 1 - slot;

        if let Ok(next_batch_host) = receiver.recv() {
            unsafe {
                copy_stream.wait(&done[next]).map_err(unexpected)?;

                for copy in
                    next_batch_host.copy_to_device_async(&copy_stream, &batches_on_device[next]).map_err(unexpected)?
                {
                    copy.release_unsynced();
                }

                copy_stream.record(&copied[next]).map_err(unexpected)?;
            }

            // frees the batch of two steps ago, whose copy finished before that step ran
            batches_on_host[next] = Some(next_batch_host);

            for (id, name) in &input_names {
                *tensor_map.get_mut(id).unwrap() = batches_on_device[next].get(name).unwrap().clone();
            }
        } else {
            batch_queued = false;
        }

        if pipelined && batch_queued && step.batch() != step.batches_per_superbatch() - 1 {
            in_flight = Some(queued);
        } else {
            report!(queued);
        }

        slot = next;
        step.step();
    }

    // the last step is always reported straight away
    debug_assert!(in_flight.is_none());

    // nothing may still be copying from the host batches or into the device ones
    copy_stream.sync().map_err(unexpected)?;
    compute_stream.sync().map_err(unexpected)?;
    drop(batches_on_host);

    dataloader.join().map_err(|_| DataLoadingError::Message("Data loader panicked".into()))??;

    if !step.finished() {
        return Err(DataLoadingError::Message("Data loader ended before all scheduled batches completed".into()).into());
    }

    observer(&TrainingEvent::RunCompleted { elapsed: timer.elapsed() });

    Ok(())
}
