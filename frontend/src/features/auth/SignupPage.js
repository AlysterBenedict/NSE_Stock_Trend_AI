import React, { useState } from 'react';
import { Callout, Field, Icon, Spinner } from '../../components/common/ui';
import { auth, createUserWithEmailAndPassword } from '../../services/firebaseAuth';
import AuthDossier from './AuthDossier';

const SPECS = [
  {
    term: 'NSE 100 Coverage',
    detail: 'Live constituent quotes, intraday breadth, sector rotation quadrants, and company fundamentals.',
  },
  {
    term: 'Model Benchmarks',
    detail: 'Evaluate out-of-sample directional accuracy, MAPE, Rank IC, and calibrated 90% confidence intervals.',
  },
  {
    term: 'Integrated AI',
    detail: 'Context-aware TrendAI market research drawer and persistent FinTeach curriculum.',
  },
];

const SignupPage = ({ toggleForm }) => {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const handleSignup = async (e) => {
    e.preventDefault();
    setError('');
    if (password !== confirmPassword) {
      setError('Passwords do not match.');
      return;
    }
    if (password.length < 8 || !/[A-Za-z]/.test(password) || !/\d/.test(password)) {
      setError('Password must be at least 8 characters and include a letter and a number.');
      return;
    }
    setLoading(true);
    try {
      await createUserWithEmailAndPassword(auth, email, password);
    } catch (err) {
      if (err.code === 'auth/invalid-email') {
        setError('Please enter a valid email address.');
      } else if (err.code === 'auth/weak-password') {
        setError('Password is too weak. Use at least 8 characters with letters and numbers.');
      } else {
        setError('Unable to create account with these details. Please verify your email or log in.');
      }
      if (process.env.NODE_ENV !== 'production') {
        console.error('Signup failed:', err.code);
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-layout">
      <AuthDossier
        headline="Create your quantitative NSE research workspace."
        lead="Set up your NeuroStock account to run multi-horizon forecasts, screen cross-sectional alpha across NSE 100 equities, and simulate portfolio stress scenarios."
        specs={SPECS}
      />

      <section className="card auth-card">
        <div className="auth-card__header">
          <h2>Sign Up</h2>
          <p>Create an account with your email and a password.</p>
        </div>

        <form className="auth-form" onSubmit={handleSignup}>
          <Field label="Email" htmlFor="signup-email">
            <div className="input-shell">
              <Icon name="mail" size={18} className="input-shell__icon" />
              <input
                type="email"
                id="signup-email"
                className="input input--with-icon"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
                autoComplete="email"
                placeholder="name@example.com"
              />
            </div>
          </Field>

          <Field label="Password" hint="Min. 8 chars (letter + number)" htmlFor="signup-password">
            <div className="input-shell">
              <Icon name="lock" size={18} className="input-shell__icon" />
              <input
                type={showPassword ? 'text' : 'password'}
                id="signup-password"
                className="input input--with-icon input--with-action"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                minLength="8"
                autoComplete="new-password"
                placeholder="Create a strong password"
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

          <Field label="Confirm Password" htmlFor="confirm-password">
            <div className="input-shell">
              <Icon name="verified_user" size={18} className="input-shell__icon" />
              <input
                type={showConfirm ? 'text' : 'password'}
                id="confirm-password"
                className="input input--with-icon input--with-action"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                required
                autoComplete="new-password"
                placeholder="Re-enter your password"
              />
              <button
                type="button"
                className="input-shell__toggle"
                onClick={() => setShowConfirm((prev) => !prev)}
                aria-label={showConfirm ? 'Hide confirm password' : 'Show confirm password'}
              >
                <Icon name={showConfirm ? 'visibility_off' : 'visibility'} size={18} />
              </button>
            </div>
          </Field>

          {error && (
            <Callout tone="error" icon="error">
              {error}
            </Callout>
          )}

          <button type="submit" className="btn btn--primary btn--block" disabled={loading}>
            {loading ? <Spinner size="sm" /> : <Icon name="person_add" size={18} />}
            <span>{loading ? 'Signing up...' : 'Sign Up'}</span>
          </button>
        </form>

        <p className="auth-toggle">
          Already have an account?{' '}
          <button type="button" className="link-btn" onClick={() => toggleForm('login')}>
            Login
          </button>
        </p>
      </section>
    </div>
  );
};

export default SignupPage;
