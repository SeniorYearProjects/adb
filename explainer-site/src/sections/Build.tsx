import { Chapter, Note, Prose, Sub } from "../components/layout";
import { Term } from "../components/Term";
import CandidatesFigure from "../figures/CandidatesFigure";
import ConnectFigure from "../figures/ConnectFigure";
import EntriesFigure from "../figures/EntriesFigure";
import MergeFigure from "../figures/MergeFigure";
import PartitionFigure from "../figures/PartitionFigure";
import PipelineFigure from "../figures/PipelineFigure";
import PQFigure from "../figures/PQFigure";
import PruneFigure from "../figures/PruneFigure";
import ReorderFigure from "../figures/ReorderFigure";

export default function Build() {
  return (
    <Chapter
      id="build"
      n="03"
      kicker="Building the index"
      title={
        <>
          Nine stages, <em>one graph</em>
        </>
      }
    >
      <Prose>
        <p className="lede">
          The <Term k="index">index</Term> is built once, before any query, in nine stages. Together they link every
          vector to a few well-chosen neighbours and give it the short codes a query steers by.
        </p>
        <p>
          The figures in this chapter run the same stages on a few hundred points in 2D, so you can watch them. The
          real vectors have 64 dimensions and distances are measured on the unit sphere, but the rules are the same.
        </p>
      </Prose>

      <PipelineFigure n="3.1" />

      <Prose>
        <Sub tag="Stage 1" id="stage-partition">
          Partition
        </Sub>
        <p>
          <Term k="kmeans">k-means</Term> splits the database into 32,768 groups called <Term k="leaf">leaves</Term>,
          about 600 vectors each. It is trained on a random sample of 2,097,152 vectors for 10 rounds, then every vector
          is assigned to its closest centre. Queries never use the leaves. They exist only to make the next stages fast.
        </p>
      </Prose>

      <PartitionFigure n="3.2" />

      <Prose>
        <Sub tag="Stage 2" id="stage-reorder">
          Reorder
        </Sub>
        <p>
          The leaves are put in an order where similar leaves sit next to each other (the leaf centres are split in two
          halves, each half again, and so on), and the database is copied in that order. A vector's position in this
          copy becomes its ID inside the index; <code>id_map.u32</code> remembers the original row of every ID.
        </p>
        <p>
          The point: a vector's neighbours live in the same or nearby leaves, so after renumbering their IDs are close
          to its own. Close IDs have small differences, and small numbers take few bits. That is what makes the
          neighbour lists small in chapter 4.
        </p>
      </Prose>

      <ReorderFigure n="3.3" />

      <Prose>
        <Sub tag="Stage 3" id="stage-knn">
          Candidates
        </Sub>
        <p>
          Every vector needs a list of close vectors to choose its links from. Comparing every pair would take 400
          trillion comparisons. Instead each vector is compared only with the members of its 64 nearest leaves (about
          38,000 vectors), and keeps the best 96 as candidates.
        </p>
      </Prose>

      <CandidatesFigure n="3.4" />

      <Prose>
        <Sub tag="Stage 4" id="stage-prune">
          Robust prune
        </Sub>
        <p>
          Linking every vector to its 48 closest candidates gives a bad graph: the links bunch up in one direction and a
          search has no roads out. <Term k="prune">Robust prune</Term>, from the DiskANN paper, picks links that point
          in different directions.
        </p>
        <p>
          It goes through the candidates closest first and keeps the closest. Then it drops every candidate{" "}
          <em>c</em> that the kept one already covers, meaning <Term k="alpha">α</Term> × distance(kept, <em>c</em>) ≤
          distance(vector, <em>c</em>). Then it keeps the closest of what is left, drops what that one covers, and so
          on, up to 48 links. If I can already reach you through a link I kept, I do not need a direct link to you.
        </p>
      </Prose>

      <PruneFigure n="3.5" />

      <Prose>
        <Sub tag="Stages 5 and 6" id="stage-merge">
          Reverse and merge
        </Sub>
        <p>
          The links so far go one way. Stage 5 collects, for every vector, the links pointing at it and keeps the 48
          most similar. Stage 6 merges forward and reverse links and prunes again with α = 1.2. Then a second, stricter
          prune with α = 1.05 thins the lists: the cap stays 48, but the average drops to 17.
        </p>
        <p>
          Removing links looks backwards. But every link the walk follows costs bytes for its code, so a sparser graph,
          walked a few steps longer, reaches the same recall for less. We built the graph with α = 1.02, 1.05 and 1.08;
          both directions scored worse.
        </p>
      </Prose>

      <MergeFigure n="3.6" />

      <Prose>
        <Sub tag="Stage 7" id="stage-codes">
          The navigation code
        </Sub>
        <p>
          The walk judges neighbours by a 16-byte code instead of the 256-byte vector. This is{" "}
          <Term k="pq">product quantization</Term>. The 64 dimensions are cut into 32 pairs. For each pair, k-means
          finds 16 typical points (trained on 200,000 vectors). Each pair of a vector is replaced by the number of its
          closest point, 0 to 15, which fits in 4 bits. 32 pairs × 4 bits = 16 bytes.
        </p>
        <p>
          Two refinements. The dimensions are dealt to the pairs in a snake order of variance, so every pair carries
          about the same amount of information. And codes are chosen score-aware (the idea behind Google's ScaNN): an
          error along the vector's own direction counts 1 + η = 9 times more than an error sideways, because that is
          the error that changes the dot product with nearby queries.
        </p>
        <p>
          The <Term k="codebook">codebook</Term> is 32 × 16 × 2 int8 numbers plus 32 scales: 1,088 bytes. Every query
          re-reads it, so it has to stay tiny. That is why each pair gets only 16 points.
        </p>
      </Prose>

      <PQFigure n="3.7" />

      <Prose>
        <Sub tag="Stage 8" id="stage-entries">
          Entry points
        </Sub>
        <p>
          A walk needs places to start. Each leaf's <Term k="medoid">medoid</Term> (the real vector closest to its
          centre) is a candidate. The 32,768 leaf centres are grouped into 256 super-clusters, weighted by leaf size,
          and the best medoid of each becomes an entry point. The root is the entry closest to the average direction of
          the whole database.
        </p>
        <p>
          Queries use a smaller set: 32 entry points (the root plus 31 medoids of a k-means on 200,000 vectors), stored
          with their codes in <code>meta.bin</code>.
        </p>
      </Prose>

      <EntriesFigure n="3.8" />

      <Prose>
        <Sub tag="Stage 9" id="stage-connect">
          Connect
        </Sub>
        <p>
          After all the pruning, 3,203 of the 20 million vectors could not be reached from the root by following links.
          A vector the walk cannot reach can never be returned. Each one gets a link from its best reachable candidate:
          into a free slot if that candidate has one, otherwise replacing the candidate's most linked-to neighbour. Then
          reachability is checked again, until every vector can be reached.
        </p>
      </Prose>

      <ConnectFigure n="3.9" />

      <Prose>
        <Note title="Then the files are written">
          With the graph and the codes done, the build writes the files queries read: the packed neighbour lists, the
          residual codes, the two int8 copies and <code>meta.bin</code>. That is the next chapter.
        </Note>
      </Prose>
    </Chapter>
  );
}
