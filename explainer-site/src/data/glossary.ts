export const GLOSSARY: Record<string, { t: string; d: string }> = {
  vector: { t: "Vector", d: "A list of numbers that describes something, here one subtitle line. Each of ours has 64 numbers." },
  float32: { t: "float32", d: "The standard 4-byte format for a decimal number. 64 of them make one 256-byte vector." },
  cosine: {
    t: "Cosine similarity",
    d: "How closely two vectors point the same way: 1 means the same direction, 0 unrelated, −1 opposite. For vectors of length 1 it equals the dot product.",
  },
  dot: { t: "Dot product", d: "Multiply the two vectors number by number and add the 64 results. One number comes out." },
  recall: {
    t: "Recall@10",
    d: "Out of the true 10 closest vectors, how many the search returned, averaged over all queries. 0.9 means 9 of 10 on average.",
  },
  index: { t: "Index", d: "Extra files built once, ahead of time, so a search does not have to read the whole database." },
  graph: { t: "Graph", d: "Every vector keeps a short list of links to vectors that are similar to it. A search moves along those links." },
  width: {
    t: "Width L",
    d: "How many candidates the walk keeps in its list. The one setting the evaluator changes: bigger L means more work and better recall.",
  },
  kmeans: {
    t: "k-means",
    d: "Splits points into k groups: pick k centres, give every point to its closest centre, move each centre to the average of its points, repeat.",
  },
  leaf: { t: "Leaf", d: "One of the 32,768 groups that k-means splits the database into, about 600 vectors each." },
  medoid: { t: "Medoid", d: "The real vector closest to a group's centre. Unlike the centre, it exists in the database, so a walk can start from it." },
  centroid: { t: "Centre (centroid)", d: "The average position of a group of vectors." },
  prune: {
    t: "Robust prune",
    d: "Choosing a vector's links from its candidates: keep the closest, drop every candidate that the kept one already leads to, repeat.",
  },
  alpha: {
    t: "α (alpha)",
    d: "The prune setting. A candidate is dropped when α × (distance to a kept link) ≤ its distance to the vector. Bigger α drops fewer, so lists get longer.",
  },
  pq: {
    t: "Product quantization",
    d: "Compress a vector by cutting it into small pieces and replacing each piece with the number of its closest entry in a short list (the codebook).",
  },
  codebook: { t: "Codebook", d: "For each pair of dimensions, 16 typical values. A code stores which of the 16 is closest, in 4 bits." },
  lut: {
    t: "Lookup table",
    d: "The query's score against all 16 codebook entries of every pair, computed once: 32 × 16 numbers. Scoring a code is then 32 lookups and a sum.",
  },
  residual: { t: "Residual", d: "What a rough copy got wrong: the real vector minus the rough copy." },
  int8: { t: "int8", d: "A whole number stored in one byte, from −128 to 127." },
  gap: { t: "Gap", d: "The difference between two neighbour IDs in sorted order. Close IDs give small gaps, and small numbers need few bits." },
  huffman: {
    t: "Huffman code",
    d: "A way to give short labels to common things and long labels to rare ones, so no label is the start of another.",
  },
  seed: { t: "Seed", d: "A vector the walk starts from. Ours are the 8 best of 32 entry points, plus the root." },
  frontier: { t: "Frontier", d: "Candidates the walk has scored but not yet opened. It always opens the most promising one next." },
  tree: {
    t: "Decision tree",
    d: "A few yes/no questions about numbers (\u201cis this above 3.27?\u201d). Each path ends in a value; the stop model adds the values of 16 or 64 trees.",
  },
  bytes_read: { t: "bytes_read", d: "Every byte the search reads from disk: index files and database rows." },
  dist_bytes: {
    t: "dist_bytes",
    d: "The size, in bytes, of every vector or code the search compares with the query. A full float32 row counts 256.",
  },
  cost: { t: "Cost", d: "bytes_read + 100 × dist_bytes / 256, added up over a query. The number the score is built from." },
  slot: { t: "Slot", d: "A fixed 128-byte space per vector in adj_slots.bin. Vector i's list always starts at byte 128 × i." },
  memmap: { t: "Memory-mapped file", d: "A file the program can treat like an array without loading it all into memory." },
  boundary: { t: "Boundary", d: "The 10th best score. Candidates near it are the ones that might be in or out of the top 10." },
};
