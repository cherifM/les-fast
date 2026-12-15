import React from 'react';
import ReactDOM from 'react-dom/client';
import OffshoreWindFarmLab from './app/OffshoreWindFarmLab';
import ErrorBoundary from './components/ErrorBoundary';
import './index.css';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <ErrorBoundary>
      <OffshoreWindFarmLab />
    </ErrorBoundary>
  </React.StrictMode>,
);
