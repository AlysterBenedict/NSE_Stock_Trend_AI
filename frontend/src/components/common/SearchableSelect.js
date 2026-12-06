import React, { useEffect, useId, useMemo, useRef, useState } from 'react';
import './SearchableSelect.css';

const SearchableSelect = ({
  options,
  value,
  onChange,
  placeholder = 'Select...',
  id,
  ariaLabel,
}) => {
  const generatedId = useId();
  const inputId = id || `ss-input-${generatedId}`;
  const listboxId = `ss-listbox-${generatedId}`;

  const [isOpen, setIsOpen] = useState(false);
  const [searchTerm, setSearchTerm] = useState('');
  const [highlightIndex, setHighlightIndex] = useState(0);
  const wrapperRef = useRef(null);
  const optionRefs = useRef([]);

  const selectedOption = useMemo(
    () => options.find((opt) => opt.value === value),
    [options, value]
  );

  useEffect(() => {
    if (selectedOption) {
      setSearchTerm(selectedOption.label);
    } else {
      setSearchTerm('');
    }
  }, [value, selectedOption]);

  const filteredOptions = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    if (!q || (selectedOption && searchTerm === selectedOption.label)) {
      return options;
    }
    return options.filter((option) => option.label.toLowerCase().includes(q));
  }, [options, searchTerm, selectedOption]);

  useEffect(() => {
    setHighlightIndex(0);
  }, [searchTerm, isOpen]);

  useEffect(() => {
    if (isOpen && optionRefs.current[highlightIndex]) {
      optionRefs.current[highlightIndex]?.scrollIntoView?.({ block: 'nearest' });
    }
  }, [highlightIndex, isOpen]);

  useEffect(() => {
    const handleClickOutside = (event) => {
      if (wrapperRef.current && !wrapperRef.current.contains(event.target)) {
        setIsOpen(false);
        if (selectedOption) {
          setSearchTerm(selectedOption.label);
        } else {
          setSearchTerm('');
        }
      }
    };

    document.addEventListener('mousedown', handleClickOutside);
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
    };
  }, [selectedOption]);

  const commitOption = (option) => {
    if (!option) return;
    onChange(option.value);
    setSearchTerm(option.label);
    setIsOpen(false);
  };

  const handleInputChange = (e) => {
    setSearchTerm(e.target.value);
    setIsOpen(true);
  };

  const handleKeyDown = (e) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      if (!isOpen) {
        setIsOpen(true);
      } else if (filteredOptions.length > 0) {
        setHighlightIndex((prev) => (prev + 1) % filteredOptions.length);
      }
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      if (!isOpen) {
        setIsOpen(true);
      } else if (filteredOptions.length > 0) {
        setHighlightIndex((prev) => (prev - 1 + filteredOptions.length) % filteredOptions.length);
      }
    } else if (e.key === 'Enter' && isOpen) {
      if (filteredOptions[highlightIndex]) {
        e.preventDefault();
        commitOption(filteredOptions[highlightIndex]);
      }
    } else if (e.key === 'Escape' && isOpen) {
      e.preventDefault();
      setIsOpen(false);
      setSearchTerm(selectedOption ? selectedOption.label : '');
    } else if (e.key === 'Tab') {
      setIsOpen(false);
    }
  };

  const activeDescendantId =
    isOpen && filteredOptions[highlightIndex]
      ? `${listboxId}-opt-${highlightIndex}`
      : undefined;

  return (
    <div className={`searchable-select-wrapper${isOpen ? ' is-open' : ''}`} ref={wrapperRef}>
      <div className="searchable-input-container">
        <span className="searchable-lead material-symbols-outlined icon" aria-hidden="true">
          search
        </span>
        <input
          id={inputId}
          type="text"
          role="combobox"
          aria-expanded={isOpen}
          aria-controls={listboxId}
          aria-autocomplete="list"
          aria-activedescendant={activeDescendantId}
          aria-label={ariaLabel}
          className="searchable-input"
          value={searchTerm}
          onChange={handleInputChange}
          onClick={() => setIsOpen(true)}
          onFocus={(e) => e.target.select()}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
        />
        <button
          type="button"
          tabIndex={-1}
          aria-label={isOpen ? 'Close options' : 'Show options'}
          className="searchable-toggle"
          onClick={() => setIsOpen((prev) => !prev)}
        >
          <span className={`arrow-icon icon ${isOpen ? 'open' : ''}`} aria-hidden="true">
            expand_more
          </span>
        </button>
      </div>
      {isOpen && (
        <ul id={listboxId} className="searchable-options-list" role="listbox">
          {filteredOptions.length > 0 ? (
            filteredOptions.map((option, idx) => {
              const isSelected = option.value === value;
              const isHighlighted = idx === highlightIndex;
              return (
                <li
                  key={option.value}
                  id={`${listboxId}-opt-${idx}`}
                  ref={(el) => {
                    optionRefs.current[idx] = el;
                  }}
                  role="option"
                  aria-selected={isSelected}
                  className={`searchable-option${isSelected ? ' selected' : ''}${isHighlighted ? ' is-highlighted' : ''}`}
                  onMouseEnter={() => setHighlightIndex(idx)}
                  onMouseDown={(e) => {
                    e.preventDefault();
                    commitOption(option);
                  }}
                >
                  <span>{option.label}</span>
                  {isSelected && (
                    <span className="icon searchable-check" aria-hidden="true">
                      check
                    </span>
                  )}
                </li>
              );
            })
          ) : (
            <li className="searchable-option no-results">No results found</li>
          )}
        </ul>
      )}
    </div>
  );
};

export default SearchableSelect;
