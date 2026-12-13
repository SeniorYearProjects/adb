import { Chapter, Code, Note, Prose, Sub } from "../components/layout";
import { Term } from "../components/Term";
import AdcFigure from "../figures/AdcFigure";
import BillFigure from "../figures/BillFigure";
import MetaFigure from "../figures/MetaFigure";
import RerankFigure from "../figures/RerankFigure";
import StagedFigure from "../figures/StagedFigure";
import StopFigure from "../figures/StopFigure";
import WalkFigure from "../figures/WalkFigure";

export default function Query() {
  return (
    <Chapter
      id="query"
      n="05"
      kicker="One query, step by step"
      title={
        <>
          Four steps, <em>about 33,000</em> units
        </>
      }
    >
      <Prose>
        <p className="lede">
          Everything so far happens once. This chapter is what happens every time someone calls{" "}
          <code>retrieve(query, L)</code>: four steps, with the real numbers for L = 136, the cheapest width.
        </p>
        <Code file="vec_db.py · VecDB.retrieve_one, shortened">{`hdr, dist = read_meta(reader, index)              # step 1
ids, scores, d = graph_walk(reader, index, q, L, …) # step 2
refined = refine_set(…)                             # step 3
rows = self._rerank(…)                              # step 4
return rows[:10], reader.bytes_read, dist_bytes`}</Code>

        <Sub tag="Step 1">Read meta.bin</Sub>
        <p>One read of 2,084 bytes brings everything the query needs to get started.</p>
      </Prose>

      <MetaFigure n="5.1" />

      <Prose>
        <p>
          From the codebook and the query, the search builds a <Term k="lut">lookup table</Term>: the query's dot
          product with each of the 16 points of each of the 32 pairs, 512 numbers. After that, the score of any
          navigation code is 32 table lookups added up, with no vector arithmetic at all.
        </p>
      </Prose>

      <AdcFigure n="5.2" />

      <Prose>
        <p>
          Then it scores the 32 entry points (their codes came with <code>meta.bin</code>, so no extra read is needed)
          and starts from the best 8 plus the root, the <Term k="seed">seeds</Term>. The codebook, the two scale vectors
          and the 32 entry codes count as 1,856 distance bytes.
        </p>

        <Sub tag="Step 2">The graph walk</Sub>
        <p>
          This is where almost all the cost goes. The walk keeps a candidate list of the <Term k="width">L</Term> best
          vectors it has scored. Then it repeats: take the best candidate it has not opened yet, read its neighbour
          list, score every neighbour it has not seen using the navigation code, and put the neighbour in the list if it
          beats the worst entry. It stops when the best unopened candidate is worse than everything in a full list,
          because nothing better can be reached from there.
        </p>
      </Prose>

      <WalkFigure n="5.3" />

      <Prose>
        <p>
          A small L gives up early: cheap, but it can miss neighbours sitting behind a slightly worse path. A big L
          explores more side roads: better recall, more bytes. That is the knob. At L = 136 the real walk opens 112.7
          vectors and scores 1,440 neighbours per query; at L = 22,000 it opens 1,655 and scores 17,362.
        </p>

        <Sub tag="Step 2, detail">Reading a code a few bytes at a time</Sub>
        <p>
          Most scored neighbours never make it into the list, and the walk can often tell after a few bytes of their
          code. A navigation score is a sum of 16 parts, one per code byte. For a given query some bytes swing the
          score a lot and some barely matter, so the bytes are ranked by how much they vary and the most decisive ones
          are read first.
        </p>
        <p>
          After 4 bytes there is a partial score. Add the most the 12 unread bytes could plausibly add (their average
          plus <em>z</em> standard deviations). If even that cannot beat the worst score in the list, the neighbour is
          dropped, having cost 4 bytes instead of 16. If not, one more byte is read and the test is repeated, with a
          slightly smaller <em>z</em>, up to 12 bytes.
        </p>
        <p>
          Sharper still: a neighbour is similar to the vector it was reached from (its parent), and the walk already
          holds the parent's full code. The parent's score on the unread bytes predicts the child's, which gives a
          tighter bound that is tested after every single byte.
        </p>
      </Prose>

      <StagedFigure n="5.4" />

      <Prose>
        <p>
          At L = 136 this brings the average down to 9.48 bytes per scored neighbour; only 559 of the 1,440 are read
          whole. Every byte read this way is counted, in both bytes_read and dist_bytes.
        </p>

        <Sub tag="Step 2, detail">When to stop</Sub>
        <p>
          The textbook stop is safe but slow: for most queries the true top 10 was found long before. So every 8 steps
          (every 32 for wide searches) a small learned model looks at 16 numbers about the walk, such as how long since a
          new vector entered the top 10, how the 10th best score moved lately and how far the next candidate is from
          it, and estimates how safe it is to stop now.
        </p>
        <p>
          The model is a set of boosted <Term k="tree">decision trees</Term>: 16 small trees for narrow searches (368
          bytes) and 64 for L ≥ 640 (2,150 bytes). Each tree asks three yes-or-no questions and returns a number. The
          numbers are added to a bias, and if the total passes a threshold, the walk ends. The threshold grows with L,
          so a bigger L means a more careful search.
        </p>
      </Prose>

      <StopFigure n="5.5" />

      <Prose>
        <p>
          Two safety rails sit on top. A walk stops when its own cost reaches 1,500,000, which caps the hardest queries.
          And from L = 4,500 there is a patience rule: stop when the top 10 has not changed for L / 5 steps.
        </p>

        <Sub tag="Steps 3 and 4">Refine and rerank</Sub>
        <p>
          The walk's scores come from 16-byte codes, so they are rough. Step 3 reads the 16-byte{" "}
          <Term k="residual">residual</Term> code, which stores what the navigation code got wrong at 2 bits per
          dimension, for the best candidates: at most 1.5 × L of them, and only those within a margin of the 10th best
          score. At L = 136 that is 159 candidates.
        </p>
        <p>
          Step 4 settles the top 10. A candidate ahead of 11th place by more than twice the possible error is surely
          in; one behind 10th place by more than that is surely out. The unsure ones near the{" "}
          <Term k="boundary">boundary</Term> go down a ladder: the 64-byte int8 copy; then the 64-byte int8 residual,
          which bounds every coordinate's error exactly; then, for the few still undecided, the real 256-byte float32
          row from the database.
        </p>
      </Prose>

      <RerankFigure n="5.6" />

      <Prose>
        <p>
          Finally the IDs are mapped back to database rows through <code>id_map.u32</code> (4 bytes each), ties go to
          the lower row, and the 10 rows are returned together with the two counters.
        </p>

        <Sub tag="The bill">What one query costs</Sub>
      </Prose>

      <BillFigure n="5.7" />

      <Prose>
        <Note title="At L = 136">
          25,389 bytes read and 20,586 distance bytes: a cost of 33,431 per query, averaged over 30,000 queries. The
          navigation codes alone are 54% of the bytes read. Brute force costs 7.12 billion.
        </Note>
      </Prose>
    </Chapter>
  );
}
