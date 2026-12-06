import React from 'react';
import SafeMarkdown from '../../components/common/SafeMarkdown';
import { Badge, Card, Icon, PageHeader } from '../../components/common/ui';
import { getGeneralFinancialKnowledge } from '../../services/apiClient';
import { useChatSession } from './useChatSession';

const SUGGESTIONS = [
  'What is a P/E Ratio?',
  'Explain Inflation briefly',
  'How to start investing?',
  'Difference between Stocks and Bonds',
  'What is Risk Management?',
];

const FinancialEducationTutor = () => {
  const {
    messages,
    input,
    setInput,
    isLoading,
    messagesEndRef,
    handleSend,
    handleKeyPress,
  } = useChatSession(
    "Hello! I'm FinTeach. I can help you understand financial concepts, investment strategies, and market terminology.\n\nWhat would you like to learn today?",
    async (question, signal) => {
      const data = await getGeneralFinancialKnowledge(question, signal);
      return data.answer;
    },
    'I encountered a connection error. Please check if the server is running.'
  );

  return (
    <div className="page-stack">
      <PageHeader
        title="FinTeach Financial Tutor"
        description="Ask questions on valuation ratios, portfolio construction, macroeconomics, and risk principles. Your session stays preserved as you switch tabs."
        actions={
          <Badge tone="primary" icon="verified">
            Session Persistent
          </Badge>
        }
      />

      <Card className="tutor-shell">
        <div className="tutor-messages">
          {messages.map((msg, index) => (
            <div key={index} className={`tutor-entry tutor-entry--${msg.role}`}>
              <div className="tutor-entry__meta">
                <Icon name={msg.role === 'user' ? 'person' : 'school'} size={15} />
                <span>{msg.role === 'user' ? 'Your Question' : 'FinTeach'}</span>
              </div>
              <div className={`tutor-entry__body tutor-entry__body--${msg.role}`}>
                <div className="markdown-body read-prose">
                  <SafeMarkdown>{msg.text}</SafeMarkdown>
                </div>
              </div>
            </div>
          ))}

          {isLoading && (
            <div className="tutor-entry tutor-entry--bot">
              <div className="tutor-entry__meta">
                <Icon name="school" size={15} />
                <span>FinTeach</span>
              </div>
              <div className="tutor-entry__body tutor-entry__body--bot">
                <div className="typing-dots" aria-label="Thinking">
                  <span />
                  <span />
                  <span />
                </div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="tutor-composer">
          <div className="suggestion-strip" role="group" aria-label="Suggested topics">
            {SUGGESTIONS.map((s) => (
              <button
                key={s}
                type="button"
                className="suggestion-pill"
                onClick={() => handleSend(s)}
                disabled={isLoading}
              >
                <Icon name="lightbulb" size={14} />
                <span>{s}</span>
              </button>
            ))}
          </div>

          <div className="composer-bar">
            <input
              type="text"
              className="composer-bar__input"
              aria-label="Ask a financial question"
              placeholder="Ask a financial question..."
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyPress}
              disabled={isLoading}
            />
            <button
              type="button"
              className="composer-bar__send"
              onClick={() => handleSend(input)}
              disabled={isLoading || !input.trim()}
              aria-label="Send message"
            >
              <Icon name="arrow_upward" size={20} />
            </button>
          </div>
        </div>
      </Card>
    </div>
  );
};

export default FinancialEducationTutor;
