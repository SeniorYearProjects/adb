import { Chapter, Prose, Sub } from "../components/layout";
import { Term } from "../components/Term";
import DiskFigure from "../figures/DiskFigure";
import GapFigure from "../figures/GapFigure";
import HuffmanFigure from "../figures/HuffmanFigure";

export default function Disk() {
  return (
    <Chapter
      id="disk"
      n="04"
      kicker="What is on disk"
      title={
        <>
          292 bytes <em>per vector</em>
        </>
      }
    >
      <Prose>
        <Sub tag="4.1">Neighbour lists as gaps</Sub>
        <p>
          A plain neighbour list is 48 IDs × 4 bytes = 192 bytes. Thanks to the renumbering, most neighbours have IDs
          close to the vector's own, so the list is stored as <Term k="gap">gaps</Term> instead.
        </p>
        <p>
          The neighbours above the vector's ID are sorted upward and stored as differences going out from the vector;
          the ones below go downward the same way. Each gap is then written as a label that says how many binary digits
          the gap has, followed by those digits without the leading 1 (it is always 1, so it is not stored).
        </p>
      </Prose>

      <GapFigure n="4.1" />

      <Prose>
        <p>
          The list starts with a 12-bit header: 6 bits for the number of neighbours and 6 bits for how many are above.
          This list of 48 takes 541 bits, 68 bytes instead of 192. Over the whole index the average list is 36.3 bytes
          and the longest is 117.
        </p>

        <Sub tag="4.2">The labels</Sub>
        <p>
          The labels are a <Term k="huffman">Huffman code</Term>: gap sizes that occur often get short labels and rare
          ones get long labels. The build counts how often each of the 26 size classes occurs in a sample of 200,000
          lists and builds the code from those counts. No label may be longer than 12 bits, because the reader decodes
          a label by looking up the next 12 bits in a table. If a label comes out longer, every count is halved (plus
          one), which makes rare classes weigh relatively more, and the code is built again.
        </p>
      </Prose>

      <HuffmanFigure n="4.2" />

      <Prose>
        <p>
          Only the 26 label lengths are stored, one byte each, in <code>header.bin</code> and <code>meta.bin</code>.
          Writer and reader rebuild the same labels from them with the canonical-code rule: shorter labels first, then
          by class.
        </p>

        <Sub tag="4.3">One slot per vector</Sub>
        <p>
          Every list sits in a fixed 128-byte <Term k="slot">slot</Term>: byte 0 holds the list's length in bytes, then
          come the bits, then zeros. Vector <em>i</em>'s slot starts at byte 128 × <em>i</em>, so a query finds a list
          with one multiplication, without any directory, and reads only 1 + length bytes. If a list ever needs more
          than 127 bytes, its last neighbour is dropped and it is packed again.
        </p>
        <p>
          The price is empty space: the slot file is 2.56 GB, of which only 725.6 MB is list data. But a query never
          reads the padding, so it never pays for it.
        </p>

        <Sub tag="4.4">Everything the index stores</Sub>
        <p>
          The neighbour list is one of six things stored per vector. Hover over the bar to see what each part is, why
          it is there and which query step reads it.
        </p>
      </Prose>

      <DiskFigure n="4.3" />

      <Prose>
        <p>
          Altogether 292 bytes per vector, 5.84 GB for 20 million. That is a bit more than the database itself. Index
          size is reported but not scored, and a query touches only a sliver of it.
        </p>
      </Prose>
    </Chapter>
  );
}
