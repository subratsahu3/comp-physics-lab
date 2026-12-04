import React from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
  errorStack: string;
}

interface ErrorBoundaryProps {
  children: React.ReactNode;
  onReset?: () => void;
}

export class ErrorBoundary extends React.Component<
  ErrorBoundaryProps,
  ErrorBoundaryState
> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = {
      hasError: false,
      errorMessage: '',
      errorStack: '',
    };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || 'Unexpected simulation rendering error',
      errorStack: error?.stack || '',
    };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error('Computational Physics Lab ErrorBoundary:', error, info);
  }

  handleRecover = (): void => {
    this.setState({ hasError: false, errorMessage: '', errorStack: '' });
    if (this.props.onReset) {
      this.props.onReset();
    }
  };

  render(): React.ReactNode {
    if (this.state.hasError) {
      return (
        <div className="error-card">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, color: '#f43f5e' }}>
            <AlertTriangle size={22} />
            <h2 style={{ margin: 0, fontSize: '1.1rem' }}>
              Simulation Kernel Recovered from Fault
            </h2>
          </div>
          <p style={{ color: '#94a3c7', marginTop: 10 }}>
            {this.state.errorMessage}
          </p>
          {this.state.errorStack && (
            <pre className="error-pre">{this.state.errorStack}</pre>
          )}
          <button
            type="button"
            className="btn btn-primary"
            onClick={this.handleRecover}
            style={{ marginTop: 12 }}
          >
            <RotateCcw size={15} />
            Reset Simulation State
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
