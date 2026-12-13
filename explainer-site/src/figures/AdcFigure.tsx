import { Figure } from "../components/Figure";

export default function AdcFigure({ n }: { n: string }) {
  return (
    <Figure n={n} title="The lookup table">
      <div className="fig-placeholder">Figure in progress</div>
    </Figure>
  );
}
