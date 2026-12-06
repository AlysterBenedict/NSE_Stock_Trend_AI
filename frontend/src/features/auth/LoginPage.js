import React, { useState } from 'react';
import { Callout, Field, Icon, Spinner } from '../../components/common/ui';
import { auth, signInWithEmailAndPassword } from '../../services/firebaseAuth';
import AuthDossier from './AuthDossier';

const SPECS = [
  {
    term: 'Signal Engine',
    detail: '133 stationary & cross-sectional features across Stacking Ensemble, AttentionNet, LightGBM, CatBoost, and XGBoost.',
  },
  {
    term: 'Horizon & Replay',
    detail: 'Direct 1D–63D quantile cones (90% bands), NSE 100 Alpha Radar, and walk-forward backtests with STT cost assumptions.',
  },
  {
    term: 'Risk & Research',
    detail: '10,000-path GARCH(1,1)-t Monte Carlo portfolio optimizer, FinBERT headline scoring, and TrendAI assistant.',
  },
];

const LoginPage = ({ toggleForm }) => {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const handleLogin = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      await signInWithEmailAndPassword(auth, email, password);
    } catch (err) {
      if (
        err.code === 'auth/invalid-credential' ||
        err.code === 'auth/invalid-email' ||
        err.code === 'auth/wrong-password'
      ) {
        setError('Invalid email or password.');
      } else {
        setError('Login failed. Please try again.');
      }
      if (process.env.NODE_ENV !== 'production') {
        console.error('Login failed:', err.code);
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-layout">
      <AuthDossier
        headline="Ensemble equity forecasting & stochastic portfolio risk for NSE bluechips."
        lead="Track live constituent quotes, benchmark seven forecasting architectures side by side, simulate correlated wealth cones, and query FinBERT news catalysts in a single research workstation."
        specs={SPECS}
      />

      <section className="card auth-card">
        <div className="auth-card__header">
          <h2>Login</h2>
          <p>Sign in with your account to access forecasting tools.</p>
        </div>

        <form className="auth-form" onSubmit={handleLogin}>
          <Field label="Email" htmlFor="login-email">
            <div className="input-shell">
              <Icon name="mail" size={18} className="input-shell__icon" />
              <input
                type="email"
                id="login-email"
                className="input input--with-icon"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
                autoComplete="email"
                placeholder="name@example.com"
              />
            </div>
          </Field>

          <Field label="Password" htmlFor="login-password">
            <div className="input-shell">
              <Icon name="lock" size={18} className="input-shell__icon" />
              <input
                type={showPassword ? 'text' : 'password'}
                id="login-password"
                className="input input--with-icon input--with-action"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                autoComplete="current-password"
                placeholder="Enter your password"
              />
              <button
                type="button"
                className="input-shell__toggle"
                onClick={() => setShowPassword((prev) => !prev)}
                aria-label={showPassword ? 'Hide password' : 'Show password'}
              >
                <Icon name={showPassword ? 'visibility_off' : 'visibility'} size={18} />
              </button>
            </div>
          </Field>

          {error && (
            <Callout tone="error" icon="error">
              {error}
            </Callout>
          )}

          <button type="submit" className="btn btn--primary btn--block" disabled={loading}>
            {loading ? <Spinner size="sm" /> : <Icon name="login" size={18} />}
            <span>{loading ? 'Logging in...' : 'Login'}</span>
          </button>
        </form>

        <p className="auth-toggle">
          Don&apos;t have an account?{' '}
          <button type="button" className="link-btn" onClick={() => toggleForm('signup')}>
            Sign Up
          </button>
        </p>
      </section>
    </div>
  );
};

export default LoginPage;
