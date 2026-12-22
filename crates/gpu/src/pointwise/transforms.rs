use std::collections::{BTreeMap, BTreeSet};

use bullet_compiler::{
    ir::{NodeId, Op, OpId},
    tensor::{
        DType, IRTrace, OpType, TType, Tensor, TensorIR, TensorOp,
        operation::{SubGraph, Unary},
        transform::{IRTransform, inline::InlineSubgraphs, modify::AddOperation},
    },
};

use crate::{
    bucket::{BucketMatmul, BucketMatmulGradW},
    pointwise::FusedPointwise,
    runtime::DeviceProps,
};

/// Lower individual ops to FusedPointwise
#[derive(Clone, Debug)]
pub struct LowerPointwise(pub(crate) DeviceProps);
impl IRTransform for LowerPointwise {
    fn apply(&self, ir: &mut TensorIR) -> Result<(), IRTrace> {
        for op in ir.operations() {
            if let Some((pntwise, inputs)) = FusedPointwise::from_op(op.data().clone(), op.inputs(), &self.0).unwrap() {
                let add = AddOperation::new(inputs, Ok(TensorOp::new(pntwise)));
                ir.replace_op(op.id(), add)?;
            }
        }

        Ok(())
    }
}

/// Fuse pointwise operations greedily
#[derive(Clone, Debug)]
pub struct FusePointwise(pub(crate) DeviceProps);
impl IRTransform for FusePointwise {
    fn apply(&self, ir: &mut TensorIR) -> Result<(), IRTrace> {
        let mut cache = BTreeMap::new();
        let mut failed = BTreeSet::new();
        let mut costs = ir
            .operations()
            .into_iter()
            .filter_map(|op| {
                op.data()
                    .downcast::<FusedPointwise>()
                    .map(|pntwise| (op.id(), pntwise.ir.estimate_memory_cost().unwrap()))
            })
            .collect::<BTreeMap<_, _>>();

        loop {
            let mut candidates = BTreeSet::new();

            let ops = ir
                .ordered_operations()?
                .into_iter()
                .filter_map(|op| op.data().downcast::<FusedPointwise>().map(|_| op.id()))
                .collect::<Vec<_>>();

            for (i, &op_i) in ops.iter().enumerate() {
                'inner: for &op_j in ops.iter().skip(i + 1) {
                    if failed.contains(&(op_i, op_j)) {
                        continue;
                    }

                    if cache.contains_key(&(op_i, op_j)) {
                        candidates.insert((op_i, op_j));
                        continue 'inner;
                    }

                    // `op_i` comes before `op_j` in topo ordering so know that if there is a
                    // dependency then `op_j` is dependent on `op_i` we can only fuse `op_i`
                    // and `op_j` if there does not exist an in between op that is dependent
                    // on `op_i` and is depended upon by `op_j`
                    if can_fuse(ir, op_i, op_j)? {
                        let (subgraph, inputs, outputs) = fuse_subgraphs(ir, op_i, op_j)?;
                        if let Some(pntwise) = FusedPointwise::new(subgraph.clone(), &self.0)? {
                            let new_cost = pntwise.ir.estimate_memory_cost()?;
                            let old_cost = *costs.get(&op_i).unwrap() + *costs.get(&op_j).unwrap();

                            if new_cost.get() <= old_cost.get() {
                                let saving = old_cost.get() - new_cost.get();
                                cache.insert((op_i, op_j), (pntwise, inputs, outputs, new_cost, saving));
                                candidates.insert((op_i, op_j));
                                continue 'inner;
                            }
                        }
                    }

                    failed.insert((op_i, op_j));
                }
            }

            if candidates.is_empty() {
                break;
            } else {
                let mut argmin = *candidates.iter().next().unwrap();
                let mut max_saving = cache.get(&argmin).unwrap().4;

                for arg in candidates {
                    let (_, _, _, _, saving) = cache.get(&arg).unwrap();

                    if max_saving <= *saving {
                        max_saving = *saving;
                        argmin = arg;
                    }
                }

                if !can_fuse(ir, argmin.0, argmin.1)? {
                    cache.remove(&argmin);
                    failed.insert(argmin);
                    continue;
                }

                let (pntwise, inputs, outputs, cost, _) = cache.get(&argmin).cloned().unwrap();
                let new_outputs = ir.add_op(inputs, Ok::<_, IRTrace>(pntwise))?;
                costs.insert(ir.get_parent_op(new_outputs[0])?, cost);

                for (new, old) in new_outputs.into_iter().zip(outputs) {
                    ir.swap_outputs(new, old)?;
                }

                ir.remove_op(argmin.1)?;
                ir.remove_op(argmin.0)?;

                costs.remove(&argmin.0);
                costs.remove(&argmin.1);
                cache.remove(&argmin);
            }
        }

        Ok(())
    }
}

/// (producer, output index, node, consumers)
type Candidate = (OpId, usize, NodeId, Vec<OpId>);

/// Store large F32 tensors that one fused kernel writes and other fused kernels (or bucket matmuls,
/// as their input `x`) read (e.g. the activations a forward kernel saves for the backward) as F16:
/// the writer rounds them, the readers convert them back, halving the memory traffic for them.
/// On by default, `BULLET_F16_ACTS=0` disables it: values are rounded to 11 significant bits, and
/// small values (e.g. gradients) can flush to zero.
#[derive(Clone, Debug)]
pub struct HalfIntermediates(pub(crate) DeviceProps);

impl HalfIntermediates {
    /// Elements below which a tensor is left alone.
    const MIN_SIZE: usize = 1 << 20;

    fn enabled(&self) -> bool {
        self.0.dialect() == crate::runtime::Dialect::CudaHip
            && !self.0.is_rocm()
            && std::env::var("BULLET_F16_ACTS").map_or(true, |v| v != "0")
    }

    /// A (producer, output index, node, consumers) to convert.
    fn candidate(ir: &TensorIR, rejected: &BTreeSet<NodeId>) -> Result<Option<Candidate>, IRTrace> {
        let ops = ir.operations();

        for op in &ops {
            if op.data().downcast::<FusedPointwise>().is_none() {
                continue;
            }

            for (o, &node) in op.outputs().iter().enumerate() {
                let ty = ir.get_node(node)?.ty();
                if ty.dtype() != DType::F32
                    || ty.size().get() < Self::MIN_SIZE
                    || ir.is_output(node)
                    || rejected.contains(&node)
                {
                    continue;
                }

                let consumers = ops.iter().filter(|c| c.inputs().contains(&node)).collect::<Vec<_>>();
                if !consumers.is_empty() && consumers.iter().all(|c| Self::reads_half(c, node)) {
                    return Ok(Some((op.id(), o, node, consumers.iter().map(|c| c.id()).collect())));
                }
            }
        }

        Ok(None)
    }

    /// Whether `op` can read `node` as F16 instead.
    fn reads_half(op: &Op<Tensor>, node: NodeId) -> bool {
        Self::bucket_with_half_x(op, node).is_some() || op.data().downcast::<FusedPointwise>().is_some()
    }

    /// A bucket matmul reading `node` only as its F32 input `x`, made to read it as F16.
    fn bucket_with_half_x(op: &Op<Tensor>, node: NodeId) -> Option<TensorOp> {
        let only_x = op.inputs().iter().enumerate().all(|(i, &input)| (input == node) == (i == 1));
        if !only_x {
            return None;
        }

        if let Some(fwd) = op.data().downcast::<BucketMatmul>() {
            (fwd.x_dtype() == DType::F32).then(|| TensorOp::new(fwd.with_x_dtype(DType::F16)))
        } else if let Some(grad) = op.data().downcast::<BucketMatmulGradW>() {
            (grad.x_dtype() == DType::F32).then(|| TensorOp::new(grad.with_x_dtype(DType::F16)))
        } else {
            None
        }
    }

    /// `sub` with casts to F16 on the outputs in `outs` and from F16 to F32 on the inputs in `ins`,
    /// if it is still a pointwise kernel.
    fn with_casts(
        sub: &SubGraph,
        ins: &[usize],
        outs: &[usize],
        props: &DeviceProps,
    ) -> Result<Option<FusedPointwise>, IRTrace> {
        let mut g = TensorIR::default();

        let inputs = sub
            .inputs()
            .iter()
            .enumerate()
            .map(|(i, &ty)| g.add_input(if ins.contains(&i) { TType::new(ty.size(), DType::F16) } else { ty }))
            .collect::<Vec<_>>();

        let mut feed = Vec::new();
        for (i, &input) in inputs.iter().enumerate() {
            feed.push(if ins.contains(&i) { g.add_unary(input, Unary::Cast(DType::F32))? } else { input });
        }

        let mut outputs = g.add_op(feed, Ok::<_, IRTrace>(sub.clone()))?;
        for &o in outs {
            outputs[o] = g.add_unary(outputs[o], Unary::Cast(DType::F16))?;
        }

        for &out in &outputs {
            g.register_output(out);
        }

        g.transform(InlineSubgraphs)?;
        let sub = SubGraph::new(g, inputs, outputs)?;
        FusedPointwise::new(sub, props)
    }
}

impl IRTransform for HalfIntermediates {
    fn apply(&self, ir: &mut TensorIR) -> Result<(), IRTrace> {
        if !self.enabled() {
            return Ok(());
        }

        let mut rejected = BTreeSet::new();

        while let Some((producer, o, node, consumers)) = Self::candidate(ir, &rejected)? {
            // build every new kernel first, so that the graph is untouched if one is not pointwise
            let op = ir.get_op(producer)?.clone();
            let pntwise = op.data().downcast::<FusedPointwise>().unwrap();
            let Some(new_producer) = Self::with_casts(&pntwise.sub, &[], &[o], &self.0)? else {
                rejected.insert(node);
                continue;
            };

            let mut new_consumers = Vec::new();
            for &consumer in &consumers {
                let cop = ir.get_op(consumer)?.clone();
                if let Some(new) = Self::bucket_with_half_x(&cop, node) {
                    new_consumers.push((cop, new));
                    continue;
                }

                let cpntwise = cop.data().downcast::<FusedPointwise>().unwrap();
                let ins =
                    cop.inputs().iter().enumerate().filter(|(_, x)| **x == node).map(|(i, _)| i).collect::<Vec<_>>();
                match Self::with_casts(&cpntwise.sub, &ins, &[], &self.0)? {
                    Some(new) => new_consumers.push((cop, TensorOp::new(new))),
                    None => break,
                }
            }

            if new_consumers.len() != consumers.len() {
                rejected.insert(node);
                continue;
            }

            let new_outputs = ir.add_op(op.inputs(), Ok::<_, IRTrace>(new_producer))?;
            let half = new_outputs[o];

            for (i, (&new, &old)) in new_outputs.iter().zip(op.outputs()).enumerate() {
                if i != o {
                    ir.swap_outputs(new, old)?;
                }
            }

            for (cop, new) in new_consumers {
                let inputs = cop.inputs().iter().map(|&x| if x == node { half } else { x }).collect::<Vec<_>>();
                let new_outputs = ir.add_dyn_op(inputs, Ok(new))?;

                for (&new, &old) in new_outputs.iter().zip(cop.outputs()) {
                    ir.swap_outputs(new, old)?;
                }

                ir.remove_op(cop.id())?;
            }

            ir.remove_op(producer)?;
        }

        Ok(())
    }
}

/// Codegen FusedPointwise ops to KernelSrc
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodegenPointwise(pub DeviceProps);

impl IRTransform for CodegenPointwise {
    fn apply(&self, ir: &mut TensorIR) -> Result<(), IRTrace> {
        // lower fused pointwise to KernelSrc ops
        for op in ir.operations() {
            if let Some(pntwise) = op.data().downcast::<FusedPointwise>() {
                let name = format!("kernel{}", pntwise.id());

                let mut prepped = unsafe { pntwise.ir.lower_sparse_bwd(name.clone(), &self.0)? };
                if prepped.is_none() {
                    prepped = unsafe { pntwise.ir.lower_f16_spmm(name.clone(), &self.0)? };
                }

                if let Some(kernels) = prepped {
                    let prep_inputs = kernels.prep_inputs.iter().map(|&i| op.inputs()[i]).collect::<Vec<_>>();
                    let extra = ir.add_op(prep_inputs, Ok::<_, IRTrace>(kernels.prep))?;

                    let inputs = [op.inputs(), &extra[..]].concat();
                    let add = AddOperation::new(inputs, Ok(TensorOp::new(kernels.main)));
                    ir.replace_op(op.id(), add)?;
                    continue;
                }

                let src = unsafe { pntwise.ir.lower(name, &self.0)? };

                for (&i1, &i2) in op.data().inputs().iter().zip(src.inputs.iter()) {
                    if i1 != i2 {
                        return Err("Mismatched input types!".into());
                    }
                }

                for (&o1, &o2) in op.data().outputs().iter().zip(src.outputs.iter()) {
                    if o1 != o2 {
                        return Err("Mismatched output types!".into());
                    }
                }

                let add = AddOperation::new(op.inputs(), Ok(TensorOp::new(src)));
                ir.replace_op(op.id(), add)?;
            }
        }

        Ok(())
    }
}

fn can_fuse(ir: &TensorIR, i: OpId, j: OpId) -> Result<bool, IRTrace> {
    Ok(ir.is_immediate_dependent_op(i, j)? || !ir.is_dependent_op(j, i)?)
}

fn fuse_subgraphs(ir: &TensorIR, op_i: OpId, op_j: OpId) -> Result<(SubGraph, Vec<NodeId>, Vec<NodeId>), IRTrace> {
    let op_i = ir.get_op(op_i)?;
    let op_j = ir.get_op(op_j)?;

    let sub_i = &op_i.data().downcast::<FusedPointwise>().unwrap().sub;
    let sub_j = &op_j.data().downcast::<FusedPointwise>().unwrap().sub;

    let mut new_sub = TensorIR::default();

    let mut map = BTreeMap::new();
    let mut inputs_i = Vec::new();
    for &input in op_i.inputs() {
        let new_input = new_sub.add_input(ir.get_node(input)?.ty());
        map.insert(input, new_input);
        inputs_i.push(new_input);
    }

    let mut total_outputs = Vec::new();

    let op_j_set = op_j.inputs().iter().cloned().collect::<BTreeSet<_>>();

    let outputs_i = new_sub.add_op(inputs_i, Ok::<_, IRTrace>(sub_i.clone()))?;
    for (&out, &new_out) in op_i.outputs().iter().zip(outputs_i.iter()) {
        map.insert(out, new_out);

        if !op_j_set.contains(&out) || ir.is_output(out) || ir.get_node(out)?.children() > 1 {
            total_outputs.push(out);
            new_sub.register_output(new_out);
        }
    }

    let mut total_inputs = op_i.inputs().to_vec();

    let mut inputs_j = Vec::new();
    for &input in op_j.inputs() {
        if let Some(&new_input) = map.get(&input) {
            inputs_j.push(new_input);
        } else {
            let new_input = new_sub.add_input(ir.get_node(input)?.ty());
            map.insert(input, new_input);
            inputs_j.push(new_input);
            total_inputs.push(input);
        }
    }

    let outputs_j = new_sub.add_op(inputs_j, Ok::<_, IRTrace>(sub_j.clone()))?;
    for (&out, &new_out) in op_j.outputs().iter().zip(outputs_j.iter()) {
        map.insert(out, new_out);
        total_outputs.push(out);
        new_sub.register_output(new_out);
    }

    new_sub.transform(InlineSubgraphs)?;

    let subgraph = SubGraph::new(
        new_sub,
        total_inputs.iter().map(|x| *map.get(x).unwrap()).collect(),
        total_outputs.iter().map(|x| *map.get(x).unwrap()).collect(),
    )?;

    Ok((subgraph, total_inputs, total_outputs))
}
