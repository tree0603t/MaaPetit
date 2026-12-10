import React from 'react';
import ReactDOM from 'react-dom/client';
import { Provider as TooltipProvider } from '@radix-ui/react-tooltip';
import { Toaster } from 'sonner';
import App from './App';
import { PlanetRouteWorkbenchModal } from './components/PlanetRouteWorkbenchModal';
import './i18n';
import './index.css';
import './maapetit.css';

const isPlanetPreview =
  import.meta.env.DEV &&
  new URLSearchParams(window.location.search).get('preview') === 'planet';

if (isPlanetPreview) {
  document.documentElement.classList.add('dark');
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <TooltipProvider delayDuration={300}>
      {isPlanetPreview ? (
        <>
          <Toaster position="top-center" richColors />
          <PlanetRouteWorkbenchModal open onClose={() => {}} />
        </>
      ) : (
        <App />
      )}
    </TooltipProvider>
  </React.StrictMode>,
);
