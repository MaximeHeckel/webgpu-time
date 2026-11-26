// One invocation computes one coordinate of one token's embedding vector.
// The host sets embedding_dim from the exported model config (currently 24).
override embedding_dim: u32 = 24u;

// Four consecutive feature IDs per token: spelling, length, kind, case.
@group(0) @binding(0) var<storage, read> features: array<u32>;

// Each table is flattened row by row, with embedding_dim floats per row.
@group(0) @binding(1) var<storage, read> spelling_table: array<f32>;
@group(0) @binding(2) var<storage, read> length_table: array<f32>;
@group(0) @binding(3) var<storage, read> kind_table: array<f32>;
@group(0) @binding(4) var<storage, read> case_table: array<f32>;

// One embedding_dim-number vector per token, in the same token order.
@group(0) @binding(5) var<storage, read_write> embeddings: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
  let output_index = invocation.x;
  let token_count = arrayLength(&features) / 4u;

  // Dispatches are rounded up to groups of 64; extra invocations do no work.
  if (output_index >= token_count * embedding_dim) {
    return;
  }

  let token_index = output_index / embedding_dim;
  let coordinate = output_index % embedding_dim;
  let feature_offset = token_index * 4u;

  let spelling_id = features[feature_offset];
  let length_id = features[feature_offset + 1u];
  let kind_id = features[feature_offset + 2u];
  let case_id = features[feature_offset + 3u];

  // A zero feature row is padding, matching the Python embedding output mask.
  if (spelling_id == 0u && length_id == 0u && kind_id == 0u && case_id == 0u) {
    embeddings[output_index] = 0.0;
    return;
  }

  // Read the SAME coordinate from each of the four selected rows.
  let spelling = spelling_table[spelling_id * embedding_dim + coordinate];
  let length = length_table[length_id * embedding_dim + coordinate];
  let kind = kind_table[kind_id * embedding_dim + coordinate];
  let casing = case_table[case_id * embedding_dim + coordinate];

  // Same operation as TokenEmbeddings.forward: sum four vectors / sqrt(4).
  embeddings[output_index] = (spelling + length + kind + casing) / 2.0;
}
