import { Chapter, Note, Prose, Sub } from "../components/layout";
import { Term } from "../components/Term";
import FunnelFigure from "../figures/FunnelFigure";
import IvfFigure from "../figures/IvfFigure";

export default function Design() {
  return (
    <Chapter
      id="design"
      n="02"
      kicker="Choosing the design"
      title={
        <>
          Why a <em>graph</em>
        </>
      }
    >
      <Prose>
        <Sub tag="2.1">Why not clusters</Sub>
        <p>
          The textbook answer is an inverted file: group the vectors into clusters, and for a query, scan only the
          closest few clusters. Look at it through the cost formula. Before reading a single candidate, the query has to
          read every cluster centre and compare with all of them, and because of the no-caching rule it pays that again
          on every query. For 20 million vectors you want tens of thousands of clusters.
        </p>
      </Prose>

      <IvfFigure n="2.1" />

      <Prose>
        <p>
          With 32,768 float32 centres, that first step alone costs 11.7 million. Even 4,096 centres cost 1.46 million.
          Our whole query at the cheapest width costs 33,483. And after the centres, every scanned cluster is paid for in
          full, including its many vectors that are nowhere near the query.
        </p>

        <Sub tag="2.2">A graph instead</Sub>
        <p>
          In a <Term k="graph">graph</Term> index every vector keeps links to a few similar vectors. A search starts at
          a few known vectors and keeps opening whichever reachable vector looks closest to the query. The fixed cost is
          about 2 KB to get started; after that, a query pays only for the vectors it actually looks at, and each step
          lands closer to the answer.
        </p>
        <p>
          We use a single flat graph in the style of Vamana, the graph behind Microsoft's DiskANN. One layer means one
          neighbour list per vector, at a known place on disk. The job of the upper layers in HNSW, finding a good place
          to start, is done by 32 entry points that fit in the 2 KB start-up read.
        </p>
        <p>
          The graph gives the route, but at every step the search has to judge how close each neighbour is to the
          query. With full vectors that is 356 per neighbour. So the walk never reads full vectors. Every vector also
          has a 16-byte navigation code, and the walk steers on those. Sharper copies are read only for the last few
          candidates.
        </p>
        <Note title="The design in one line">
          A graph to choose where to look, 16-byte codes to look cheaply, and a short exact check at the end.
        </Note>
        <p>
          Here is how that plays out in one real query: thousands of vectors judged by their codes, and only a handful
          ever read in full.
        </p>
      </Prose>

      <FunnelFigure n="2.2" />
    </Chapter>
  );
}
