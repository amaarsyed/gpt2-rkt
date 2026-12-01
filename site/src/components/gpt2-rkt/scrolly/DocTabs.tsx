import { SCENES, TOC, type StepId } from './steps';

const ORDER = Object.keys(SCENES) as StepId[];

/** The entry for whatever step is on the reading line: the last one at or before it. */
function entryFor(active: StepId): StepId {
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
 * The page outline on the window's right edge. At rest it is a column of short lines, one per
 * entry, the one being read drawn long and dark. Hovering or tabbing into it opens a card
 * listing the chapters by name, in the style of Notion's page outline.
 */
export function DocTabs({ active }: { active: StepId }) {
  const current = entryFor(active);
  return (
    <nav className="sc-doc-tabs" aria-label="Chapters">
      <div className="sc-doc-lines" aria-hidden="true">
        {TOC.map(({ id, sub }) => (
          <span
            key={id}
            className="sc-doc-line"
            data-sub={sub ? '' : undefined}
            data-current={id === current ? '' : undefined}
          />
        ))}
      </div>

      <ul className="sc-doc-card">
        {TOC.map(({ id, label, sub }) => (
          <li key={id}>
            <a
              href={`#${id}`}
              className="sc-doc-item"
              data-sub={sub ? '' : undefined}
              data-current={id === current ? '' : undefined}
              aria-current={id === current ? 'location' : undefined}
              onClick={(event) => {
                event.preventDefault();
                goTo(id);
              }}
            >
              {label}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
}
