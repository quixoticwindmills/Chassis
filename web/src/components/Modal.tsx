import { useEffect, type CSSProperties, type ReactNode } from "react";
import { X } from "lucide-react";

export interface ModalProps {
  title?: string;
  subtitle?: string;
  maxWidthClass?: string;
  onClose: () => void;
  children: ReactNode;
  contentClassName?: string;
  contentStyle?: CSSProperties;
  backdropClassName?: string;
  ariaLabel?: string;
}

export function Modal({
  title,
  subtitle,
  maxWidthClass = "max-w-md",
  onClose,
  children,
  contentClassName = "ch-card rounded-xl p-5 space-y-3 text-xs",
  contentStyle,
  backdropClassName = "fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4",
  ariaLabel,
}: ModalProps) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [onClose]);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={ariaLabel ?? title}
      className={backdropClassName}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className={`w-full ${maxWidthClass} ${contentClassName}`} style={contentStyle}>
        {title && (
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <h2 className="text-base font-semibold">{title}</h2>
              {subtitle && <div className="text-[var(--ch-muted)] mt-0.5">{subtitle}</div>}
            </div>
            <button type="button" onClick={onClose} aria-label="Close" className="p-1.5 rounded-lg ch-btn shrink-0">
              <X className="w-4 h-4" />
            </button>
          </div>
        )}
        {children}
      </div>
    </div>
  );
}
