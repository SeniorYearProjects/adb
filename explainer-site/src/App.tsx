import { Progress, Toc } from "./components/Chrome";
import Build from "./sections/Build";
import Design from "./sections/Design";
import Disk from "./sections/Disk";
import Hero from "./sections/Hero";
import Problem from "./sections/Problem";
import Query from "./sections/Query";
import { DeadEnds, Knob, Limits, Recap } from "./sections/Rest";

export default function App() {
  return (
    <>
      <Progress />
      <Hero />
      <Toc />
      <main>
        <Problem />
        <Design />
        <Build />
        <Disk />
        <Query />
        <Knob />
        <Limits />
        <DeadEnds />
        <Recap />
        <footer className="end wide">
          Numbers come from the project's code and measurements over 60 query sets of 500 queries. The 2D figures run
          the same algorithms on toy data so they can be drawn.
        </footer>
      </main>
    </>
  );
}
