import { useEffect, useRef, type CSSProperties, type ReactNode } from "react";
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

const modalStack: Array<() => void> = [];
function onModalEscape(e: KeyboardEvent) {
  if (e.key !== "Escape" || e.defaultPrevented) return;
  const top = modalStack[modalStack.length - 1];
  if (!top) return;
  e.preventDefault();
  e.stopPropagation();
  top();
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
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  useEffect(() => {
    const close = () => onCloseRef.current();
    modalStack.push(close);
    if (modalStack.length === 1) window.addEventListener("keydown", onModalEscape);
    return () => {
      const idx = modalStack.lastIndexOf(close);
      if (idx >= 0) modalStack.splice(idx, 1);
      if (modalStack.length === 0) window.removeEventListener("keydown", onModalEscape);
    };
  }, []);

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
      <div className={`w-full ${maxWidthClass} ${contentClassName} max-h-[90vh] overflow-y-auto`} style={contentStyle}>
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
