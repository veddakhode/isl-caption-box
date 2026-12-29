import { useState } from 'react';
import { ArrowLeft, ArrowUpRight, BookOpen, Moon, ShieldCheck, Sun } from 'lucide-react';
import { persistStudioTheme, readStudioTheme } from './studioTheme.ts';
import './learnISL.css';

// Only a static empty state. No lesson registry, user progress, avatar, media,
// API request, or generated sign is initialized by this page.
export function isLearnRoute(pathname: string): boolean {
  return pathname === '/learn' || pathname.startsWith('/learn/');
}

export function LearnISLPage() {
  const [theme, setTheme] = useState(readStudioTheme);
  const toggleTheme = () => {
    const next = theme === 'day' ? 'night' : 'day';
    setTheme(next);
    persistStudioTheme(next);
  };
  return (
    <div className="learn-shell" data-learn-theme={theme} data-testid="learn-page">
      <header className="learn-header">
        <a className="learn-brand" href="/" aria-label="SignSaath Studio">
          <span className="learn-brand-mark" aria-hidden="true"><BookOpen size={21} /></span>
          <span>SignSaath</span>
        </a>
        <nav aria-label="Product navigation" className="learn-nav">
          <button type="button" className="learn-theme-icon-btn" onClick={toggleTheme}
            aria-label={theme === 'day' ? 'Switch to Night mode' : 'Switch to Day mode'}
            title={theme === 'day' ? 'Switch to Night mode' : 'Switch to Day mode'}>
            {theme === 'day' ? <Moon size={16} aria-hidden="true" /> : <Sun size={16} aria-hidden="true" />}
          </button>
          <span aria-current="page">Learn ISL</span>
          <a href="/"><ArrowLeft size={16} aria-hidden="true" /> Studio</a>
        </nav>
      </header>

      <main className="learn-main" id="learn-main">
        <div className="learn-intro">
          <p className="learn-eyebrow">EDUCATION FIRST</p>
          <h1>Learn Indian<br className="learn-desktop-break" /> Sign Language.</h1>
          <p className="learn-intro-copy">A dedicated, free learning space for Indian Sign Language is planned. Lessons will be added only when their permissions and Deaf-led educational review are verified.</p>
        </div>

        <section className="learn-status" aria-labelledby="learn-status-title" data-testid="learn-empty">
          <div className="learn-status-icon" aria-hidden="true"><ShieldCheck size={29} /></div>
          <div>
            <p className="learn-status-label">LESSONS NOT YET AVAILABLE</p>
            <h2 id="learn-status-title">Reviewed lessons are being prepared.</h2>
            <p>There are no released lessons, sign demonstrations, or assessments here yet. Generated or unreviewed signing will not be presented as teaching material.</p>
          </div>
        </section>

        <section className="learn-resources" aria-labelledby="learn-resources-title">
          <p className="learn-eyebrow">OFFICIAL EXTERNAL RESOURCES</p>
          <h2 id="learn-resources-title">Explore established learning resources</h2>
          <p>Visit the Indian Sign Language Research and Training Centre (ISLRTC) for its own learning resources. These links open external websites; this project is not affiliated with ISLRTC.</p>
          <div className="learn-resource-list">
            <a className="learn-resource" href="https://islrtc.nic.in/online-basic-isl-course-in-self-learning-mode/" target="_blank" rel="noopener noreferrer">
              <span><strong>ISLRTC basic ISL course</strong><span>Official self-learning course information</span></span>
              <ArrowUpRight size={20} aria-hidden="true" />
              <span className="sr-only">(opens in a new tab)</span>
            </a>
            <a className="learn-resource" href="https://islrtc.nic.in/isl-dictionary/" target="_blank" rel="noopener noreferrer">
              <span><strong>ISLRTC dictionary</strong><span>Official dictionary resource page</span></span>
              <ArrowUpRight size={20} aria-hidden="true" />
              <span className="sr-only">(opens in a new tab)</span>
            </a>
          </div>
        </section>
        <footer className="learn-footer">
          <a href="/"><ArrowLeft size={16} aria-hidden="true" /> Return to the experimental SignSaath Studio</a>
        </footer>
      </main>
    </div>
  );
}
