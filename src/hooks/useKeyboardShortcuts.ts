import { useEffect } from 'react';

interface Handlers {
  onToggleRun: () => void;
  onResetCamera: () => void;
  onToggleHelp: () => void;
  onCloseHelp: () => void;
}

/** Space = run/pause, R = reset camera, H/? = help, Esc = close help.
 *  Ignored while typing in form fields. */
export function useKeyboardShortcuts(h: Handlers) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (
        t &&
        (t.tagName === 'INPUT' ||
          t.tagName === 'SELECT' ||
          t.tagName === 'TEXTAREA' ||
          t.isContentEditable)
      )
        return;
      if (e.code === 'Space') {
        e.preventDefault();
        h.onToggleRun();
      } else if (e.code === 'KeyR') h.onResetCamera();
      else if (e.code === 'KeyH' || e.key === '?') h.onToggleHelp();
      else if (e.code === 'Escape') h.onCloseHelp();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [h]);
}
