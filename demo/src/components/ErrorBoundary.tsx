import { Component, type ErrorInfo, type ReactNode } from 'react'

interface Props {
  children: ReactNode
}

interface State {
  error: Error | null
}

/**
 * Catches render/effect errors so a map failure shows a message instead of a
 * blank page (React unmounts the whole tree on an uncaught error otherwise).
 */
export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('App error:', error, info)
  }

  render() {
    if (this.state.error) {
      return (
        <div className="flex h-full w-full items-center justify-center bg-[#0a0e1a] px-6 text-slate-300">
          <div className="max-w-lg text-center">
            <div className="mb-2 text-lg font-semibold text-red-400">Something went wrong</div>
            <p className="mb-2 text-sm text-slate-400">
              Reload the page. If the problem persists, try a different browser (WebGL support is required).
            </p>
            <pre className="mt-2 max-h-40 overflow-auto rounded bg-[#161e31] p-3 text-left text-xs text-slate-400">
              {String(this.state.error?.message ?? this.state.error)}
            </pre>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}
