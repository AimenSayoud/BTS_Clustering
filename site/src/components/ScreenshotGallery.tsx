'use client';

import { useEffect, useRef, useState } from 'react';
import { Expand, ImageIcon, X } from 'lucide-react';
import type { ScreenshotItem } from '@/types/project';

interface ScreenshotGalleryProps {
  items: ScreenshotItem[];
  repoSlug: string;
}

const basePath = process.env.NEXT_PUBLIC_BASE_PATH || '';

function resolveAsset(src: string): string {
  if (src.startsWith('http://') || src.startsWith('https://')) return src;
  return `${basePath}${src.startsWith('/') ? src : `/${src}`}`;
}

export function ScreenshotGallery({ items, repoSlug }: ScreenshotGalleryProps) {
  const [active, setActive] = useState<ScreenshotItem | null>(null);
  const [failed, setFailed] = useState<Record<string, boolean>>({});
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (active) {
      if (!dialog.open) dialog.showModal();
    } else if (dialog.open) {
      dialog.close();
    }
  }, [active]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleClose = () => {
      dialog.returnValue = '';
      setActive(null);
    };
    dialog.addEventListener('close', handleClose);

    const supportsClosedBy =
      typeof HTMLDialogElement !== 'undefined' && 'closedBy' in HTMLDialogElement.prototype;
    let pressedOutside = false;

    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };

    const onDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) dialog.close();
      pressedOutside = false;
    };

    if (!supportsClosedBy) {
      dialog.addEventListener('pointerdown', onDown);
      dialog.addEventListener('pointerup', onUp);
    }
    return () => {
      dialog.removeEventListener('close', handleClose);
      if (!supportsClosedBy) {
        dialog.removeEventListener('pointerdown', onDown);
        dialog.removeEventListener('pointerup', onUp);
      }
    };
  }, []);

  const visibleItems = items.filter((item) => !failed[item.src]);

  if (visibleItems.length === 0) {
    return (
      <div className="gallery-placeholder">
        <ImageIcon size={20} aria-hidden="true" />
        <div>
          <p className="gallery-ph-title">Visual Capture Gallery Ready</p>
          <p className="gallery-ph-sub">
            Drop screenshots or rendered outputs into <code>site/public/screenshots/</code> in{' '}
            <code>{repoSlug}</code> to display them here with full-screen inspection.
          </p>
        </div>
      </div>
    );
  }

  return (
    <>
      <div className="gallery-grid">
        {visibleItems.map((item) => {
          const url = resolveAsset(item.src);
          return (
            <figure key={item.src} className="gallery-card">
              <button
                type="button"
                className="gallery-thumb-btn"
                onClick={() => setActive(item)}
                aria-label={`Inspect ${item.title} full size`}
              >
                <img
                  src={url}
                  alt={item.caption}
                  loading="lazy"
                  onError={() => setFailed((prev) => ({ ...prev, [item.src]: true }))}
                />
                <span className="gallery-zoom-badge" aria-hidden="true">
                  <Expand size={14} /> Inspect
                </span>
              </button>
              <figcaption className="gallery-meta">
                <strong>{item.title}</strong>
                <span>{item.caption}</span>
              </figcaption>
            </figure>
          );
        })}
      </div>

      <dialog
        ref={dialogRef}
        className="lightbox-dialog"
        closedby="any"
        aria-labelledby="lightbox-title"
      >
        {active && (
          <div className="lightbox-shell">
            <header className="lightbox-header">
              <h1 id="lightbox-title" className="lightbox-title">
                {active.title}
              </h1>
              <form method="dialog">
                <button type="submit" className="icon-btn" aria-label="Close image preview" autoFocus>
                  <X size={18} aria-hidden="true" />
                </button>
              </form>
            </header>
            <div className="lightbox-body">
              <img src={resolveAsset(active.src)} alt={active.caption} className="lightbox-img" />
              <p className="lightbox-caption">{active.caption}</p>
            </div>
          </div>
        )}
      </dialog>
    </>
  );
}
