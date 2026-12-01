import { SCENES, TOC, type StepId } from './steps';

const ORDER = Object.keys(SCENES) as StepId[];

/** The tab for whatever step is on the reading line: the last chapter start at or before it. */
function tabFor(active: StepId): StepId {
  const at = ORDER.indexOf(active);
  let current = TOC[0]?.id ?? active;
  for (const entry of TOC) {
    if (ORDER.indexOf(entry.id) <= at) current = entry.id;
  }
  return current;
}

function goTo(id: StepId) {
  const el = document.getElementById(id);
  if (!el) return;
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  // Land the chapter a little above the reading line, so it is the step that takes over.
  const top = id === TOC[0]?.id ? 0 : el.getBoundingClientRect().top + window.scrollY - window.innerHeight * 0.3;
  window.scrollTo({ top: Math.max(0, top), behavior: calm ? 'auto' : 'smooth' });
}

/**
 * Vertical document tabs on the window's right edge, one per chapter, like the index tabs
 * on a folder. The chapter being read sits pulled out; the rest are tucked in until hovered.
 */
export function DocTabs({ active }: { active: StepId }) {
  const current = tabFor(active);
  return (
    <nav className="sc-doc-tabs" aria-label="Chapters">
      {TOC.map(({ id, label }) => (
        <a
          key={id}
          href={`#${id}`}
          className="sc-doc-tab"
          data-current={id === current ? '' : undefined}
          aria-current={id === current ? 'location' : undefined}
          onClick={(event) => {
            event.preventDefault();
            goTo(id);
          }}
        >
          {label}
        </a>
      ))}
    </nav>
  );
}
