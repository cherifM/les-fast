import React from 'react';

interface State {
  error: Error | null;
}

/** Catches render crashes and shows a recoverable fallback instead of a white screen. */
export default class ErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error('[ErrorBoundary]', error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="w-screen h-screen flex items-center justify-center bg-[#020917] p-8">
        <div className="max-w-md text-center">
          <p className="text-4xl mb-3">⚠️</p>
          <h1 className="text-white text-lg font-bold mb-2">Something went wrong</h1>
          <p className="text-slate-400 text-sm mb-4 font-mono break-words">
            {String(this.state.error)}
          </p>
          <button
            onClick={() => window.location.reload()}
            className="px-4 py-2 rounded-xl bg-cyan-500/20 border border-cyan-500/50 text-cyan-300 text-sm font-semibold hover:bg-cyan-500/30"
          >
            ↻ Reload simulation
          </button>
        </div>
      </div>
    );
  }
}
