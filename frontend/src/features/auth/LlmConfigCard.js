import React, { useState } from 'react';
import { Callout, Field, Icon, NvidiaMark, Spinner } from '../../components/common/ui';
import AuthDossier from './AuthDossier';

const CONFIG_SPECS = [
  {
    term: 'Primary Route',
    detail: 'Every TrendAI and FinTeach request checks your local LM Studio server first for private zero-latency inference.',
  },
  {
    term: 'Cloud Failover',
    detail: 'When local inference is offline, requests automatically fail over to nvidia/nemotron-3-ultra-550b-a55b.',
  },
  {
    term: 'Key Vault',
    detail: 'API keys are encrypted with per-account AES-256-GCM so subsequent logins enter the workspace directly.',
  },
];

const LlmConfigCard = ({ user, llmSettings, onSaveKey, onSkip }) => {
  const [apiKey, setApiKey] = useState('');
  const [showKey, setShowKey] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');

  const handleSubmit = async (e) => {
    e.preventDefault();
    const trimmed = apiKey.trim();
    if (trimmed.length < 20 || /\s/.test(trimmed)) {
      setError('Enter a valid NVIDIA API key (20–256 characters, no spaces).');
      return;
    }

    setError('');
    setSaving(true);
    try {
      await onSaveKey(trimmed);
    } catch (err) {
      setError(
        err?.response?.data?.error ||
          err?.message ||
          'Failed to save NVIDIA API key. Please verify and try again.'
      );
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="auth-layout">
      <AuthDossier
        headline="Hybrid LLM routing with encrypted cloud failover."
        lead="Configure an optional NVIDIA NIM API key so TrendAI, FinTeach, and the Investment Engine stay online whenever your local LM Studio instance is stopped."
        specs={CONFIG_SPECS}
      />

      <section className="card auth-card llm-auth-card" aria-label="NVIDIA LLM Configuration">
        <div className="llm-auth-card__brand">
          <span className="llm-auth-card__logo-badge">
            <NvidiaMark size={28} />
          </span>
          <span className={`badge ${llmSettings?.lm_studio_available ? 'badge--up' : 'badge--neutral'}`}>
            <span
              className={`llm-status-dot ${
                llmSettings?.lm_studio_available ? 'is-online' : 'is-muted'
              }`}
            />
            {llmSettings?.lm_studio_available ? 'Local LLM Online' : 'LM Studio Offline'}
          </span>
        </div>

        <div className="auth-card__header">
          <h2>NVIDIA LLM Setup</h2>
          <p>
            Signed in as <strong>{user?.email || 'Account'}</strong>. Add your NVIDIA API key for{' '}
            <code>Nemotron 550B</code> fallback, or skip to continue.
          </p>
        </div>

        <form className="auth-form" onSubmit={handleSubmit}>
          <Field
            label="NVIDIA API Key"
            hint="nvidia/nemotron-3-ultra-550b-a55b"
            htmlFor="onboarding-nvidia-key"
          >
            <div className="input-shell">
              <Icon name="key" size={18} className="input-shell__icon" />
              <input
                type={showKey ? 'text' : 'password'}
                id="onboarding-nvidia-key"
                className="input input--with-icon input--with-action mono-num"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                autoComplete="off"
                spellCheck={false}
                placeholder="nvapi-..."
              />
              <button
                type="button"
                className="input-shell__toggle"
                onClick={() => setShowKey((prev) => !prev)}
                aria-label={showKey ? 'Hide API key' : 'Show API key'}
              >
                <Icon name={showKey ? 'visibility_off' : 'visibility'} size={18} />
              </button>
            </div>
          </Field>

          <p className="llm-security-note">
            <Icon name="lock" size={14} />
            <span>AES-256-GCM encrypted &amp; bound to your account. Future logins open directly.</span>
          </p>

          {error && (
            <Callout tone="error" icon="error">
              {error}
            </Callout>
          )}

          <div className="auth-card__actions">
            <button
              type="submit"
              className="btn btn--primary btn--block"
              disabled={saving || !apiKey.trim()}
            >
              {saving ? <Spinner size="sm" /> : <Icon name="verified_user" size={18} />}
              <span>{saving ? 'Encrypting & Saving...' : 'Save & Continue'}</span>
            </button>
            <button
              type="button"
              className="btn btn--secondary btn--block"
              onClick={onSkip}
              disabled={saving}
            >
              <span>Skip</span>
              <Icon name="arrow_forward" size={17} />
            </button>
          </div>
        </form>
      </section>
    </div>
  );
};

export default LlmConfigCard;
