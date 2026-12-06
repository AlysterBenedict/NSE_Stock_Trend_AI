import React from 'react';

const CAPABILITIES = [
  '7-model ML stacking ensemble',
  'Interactive OHLC & quantile cones',
  'FinBERT sentiment & TrendAI',
];

const AppFooter = ({ showFeatures }) => (
  <footer className="app-footer">
    <div className="app-footer__inner">
      <div className="app-footer__lead">
        <span>© {new Date().getFullYear()} NeuroStock</span>
      </div>

      {showFeatures ? (
        <ul className="app-footer__features">
          {CAPABILITIES.map((label) => (
            <li key={label}>{label}</li>
          ))}
        </ul>
      ) : (
        <p className="app-footer__note">
          Forecasts are statistical estimates for research purposes and do not constitute investment advice.
        </p>
      )}
    </div>
  </footer>
);

export default AppFooter;
