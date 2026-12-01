import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { Analytics } from '@vercel/analytics/react';
import { Writeup } from './components/gpt2-rkt/Writeup';
import { shouldPlayStartup, StartupIntro } from './components/StartupIntro';
import './index.css';
import './components/iso/iso.css';
import './components/gpt2-rkt/writeup.css';

// The title intro, once per session. Before the first paint, so the page's entrance
// animations wait underneath from the start.
const playStartup = shouldPlayStartup();
if (playStartup) document.documentElement.classList.add('is-intro');

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    {/* Native scrolling: smooth on every device, with nothing in JavaScript between the
        wheel or finger and the page. */}
    <Writeup />
    <Analytics />
    {playStartup && <StartupIntro />}
  </StrictMode>,
);
