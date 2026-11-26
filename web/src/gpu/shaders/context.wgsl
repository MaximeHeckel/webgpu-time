// Match LocalContext in training/model.py: Conv1d followed by ReLU.
// The browser currently processes one sentence without padded token rows.
override embedding_dim: u32 = 24u;
override context_dim: u32 = 24u;
override window_size: u32 = 5u;

// The previous shader's output becomes this shader's input.
@group(0) @binding(0) var<storage, read> embeddings: array<f32>;

// PyTorch stores Conv1d weights as [output coordinate, input coordinate, window slot].
@group(0) @binding(1) var<storage, read> convolution_weights: array<f32>;
@group(0) @binding(2) var<storage, read> convolution_bias: array<f32>;

// One context_dim-number vector per token, in the original token order.
@group(0) @binding(3) var<storage, read_write> context_vectors: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
  let output_index = invocation.x;
  let token_count = arrayLength(&embeddings) / embedding_dim;

  if (output_index >= token_count * context_dim) {
    return;
  }

  let token_index = output_index / context_dim;
  let output_coordinate = output_index % context_dim;
  let radius = i32(window_size / 2u);
  var sum = convolution_bias[output_coordinate];

  // Each output coordinate mixes ALL embedding coordinates across the window.
  for (var input_coordinate = 0u; input_coordinate < embedding_dim; input_coordinate++) {
    for (var slot = 0u; slot < window_size; slot++) {
      let neighbor = i32(token_index) + i32(slot) - radius;

      // Outside the sentence, the input is zero (PyTorch's zero padding).
      if (neighbor < 0 || neighbor >= i32(token_count)) {
        continue;
      }

      let input_index = u32(neighbor) * embedding_dim + input_coordinate;
      let weight_index = (output_coordinate * embedding_dim + input_coordinate) * window_size + slot;

      sum += embeddings[input_index] * convolution_weights[weight_index];
    }
  }

  // ReLU: keep positive values and replace negative values with zero.
  context_vectors[output_index] = max(sum, 0.0);
}
