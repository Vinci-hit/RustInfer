use smallvec::SmallVec;

use super::{Node, Op, TensorType, ValueId};

/// Logical graph with ordered boundary inputs and outputs.
///
/// Node IDs index `nodes`; dead nodes keep their slots. For fused regions,
/// boundary inputs correspond positionally to the enclosing node's inputs.
/// IDs inside a fused subgraph are local to that subgraph.
/// This record does not yet validate edges or operation signatures.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub inputs: Vec<ValueId>,
    /// 【图参数】记录哪些 ValueId 是模型权重（对应 SafeTensors 里的权重）
    pub params: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
}

impl Graph {
    /// Appends a live node and records it as a user of each of its inputs.
    /// The caller is responsible for `ty` matching `op` and the input types.
    pub fn add_node(&mut self, op: Op, inputs: SmallVec<[ValueId; 4]>, ty: TensorType) -> ValueId {
        let id = ValueId(self.nodes.len());
        for input in &inputs {
            let users = &mut self.nodes[input.0].users;
            if !users.contains(&id) {
                users.push(id);
            }
        }
        self.nodes.push(Node {
            id,
            op,
            inputs,
            ty,
            users: SmallVec::new(),
            is_dead: false,
        });
        id
    }
}
