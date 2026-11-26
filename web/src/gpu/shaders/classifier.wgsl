// Match TokenTagger.classifier in training/model.py: one linear layer.
// The browser currently processes one sentence without padded token rows.
override context_dim: u32 = 24u;
override num_labels: u32 = 13u;

// The context shader's output becomes this shader's input.
@group(0) @binding(0) var<storage, read> context_vectors: array<f32>;

// PyTorch stores Linear weights as [label, context coordinate].
@group(0) @binding(1) var<storage, read> classifier_weights: array<f32>;
@group(0) @binding(2) var<storage, read> classifier_bias: array<f32>;

// One num_labels-number row per token, in the original token order.
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
  let output_index = invocation.x;
  let token_count = arrayLength(&context_vectors) / context_dim;

  // Dispatches round up to groups of 64; extra invocations do no work.
  if (output_index >= token_count * num_labels) {
    return;
  }

  let token_index = output_index / num_labels;
  let label_index = output_index % num_labels;
  var score = classifier_bias[label_index];

  // One invocation computes one label's score for one token:
  // bias + sum(context coordinate * that label's learned weight).
  for (var coordinate = 0u; coordinate < context_dim; coordinate++) {
    let input_index = token_index * context_dim + coordinate;
    let weight_index = label_index * context_dim + coordinate;

    score += context_vectors[input_index] * classifier_weights[weight_index];
  }

  // Keep raw scores (logits), including negatives. No ReLU or softmax here.
  scores[output_index] = score;
}
