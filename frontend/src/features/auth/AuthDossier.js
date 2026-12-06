import React from 'react';
import { BrandMark } from '../../components/common/ui';

const AuthDossier = ({ headline, lead, specs = [] }) => (
  <section className="auth-intro">
    <div className="auth-brand-row">
      <BrandMark size={44} />
      <div>
        <span className="auth-brand-row__name">NeuroStock</span>
        <span className="auth-brand-row__sub">NSE Quantitative Research Suite</span>
      </div>
    </div>

    <p className="auth-dossier__headline">{headline}</p>
    <p className="auth-intro__lead">{lead}</p>

    <dl className="auth-spec-list">
      {specs.map((item) => (
        <div key={item.term} className="auth-spec-row">
          <dt>{item.term}</dt>
          <dd>{item.detail}</dd>
        </div>
      ))}
    </dl>
  </section>
);

export default AuthDossier;
