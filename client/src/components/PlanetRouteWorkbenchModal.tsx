import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type DragEvent, type PointerEvent as ReactPointerEvent, type WheelEvent as ReactWheelEvent } from 'react';
import { createPortal } from 'react-dom';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { toast } from 'sonner';
import {
  ArrowDown,
  ArrowUp,
  Droplets,
  FolderOpen,
  Map as MapIcon,
  Maximize2,
  Minimize2,
  MousePointer2,
  Navigation,
  PanelRightClose,
  PanelRightOpen,
  RefreshCw,
  RotateCcw,
  Save,
  Sprout,
  Trash2,
  Trees,
  Undo2,
  Upload,
  X,
} from 'lucide-react';
import { getConfigDir, isTauri, joinPath } from '@/utils/paths';

export type PlanetZoneKind = 'harvest' | 'water' | 'chop';
type EditorTool = 'select' | PlanetZoneKind | 'waypoint';

export interface PlanetZone {
  id: string;
  name: string;
  kind: PlanetZoneKind;
  x: number;
  y: number;
  w: number;
  h: number;
  enabled: boolean;
}

export interface PlanetWaypoint {
  id: string;
  name: string;
  x: number;
  y: number;
}

export interface PlanetMapDocument {
  version: number;
  image_file: string;
  image_size: [number, number];
  zones: PlanetZone[];
  waypoints: PlanetWaypoint[];
}

type Selection = { type: 'zone'; index: number } | { type: 'waypoint'; index: number } | null;

type DragState =
  | { mode: 'pan'; sx: number; sy: number; ox: number; oy: number }
  | { mode: 'draw'; x0: number; y0: number; x1: number; y1: number }
  | { mode: 'move_zone'; index: number; dx: number; dy: number }
  | { mode: 'resize'; index: number; x0: number; y0: number }
  | { mode: 'move_wp'; index: number; dx: number; dy: number }
  | null;

interface Snapshot {
  zones: PlanetZone[];
  waypoints: PlanetWaypoint[];
  selected: Selection;
}

const DEFAULT_IMAGE_FILE = 'planet_panorama.png';
const HISTORY_LIMIT = 40;

const KIND_STYLE: Record<PlanetZoneKind | 'waypoint', { color: string; fill: string }> = {
  harvest: { color: '#f59e0b', fill: 'rgba(245, 158, 11, 0.22)' },
  water: { color: '#38bdf8', fill: 'rgba(56, 189, 248, 0.22)' },
  chop: { color: '#22c55e', fill: 'rgba(34, 197, 94, 0.22)' },
  waypoint: { color: '#c084fc', fill: 'rgba(192, 132, 252, 0.32)' },
};

function normalizeDoc(raw: unknown): { zones: PlanetZone[]; waypoints: PlanetWaypoint[]; imageFile?: string } {
  const doc = (raw && typeof raw === 'object' ? raw : {}) as Partial<PlanetMapDocument>;
  const zones: PlanetZone[] = Array.isArray(doc.zones)
    ? doc.zones.map((z, idx) => {
        const kind: PlanetZoneKind = z?.kind === 'water' || z?.kind === 'chop' ? z.kind : 'harvest';
        return {
          id: typeof z?.id === 'string' && z.id ? z.id : `zone_${idx + 1}`,
          name: typeof z?.name === 'string' && z.name ? z.name : `区域 ${idx + 1}`,
          kind,
          x: Number(z?.x) || 0,
          y: Number(z?.y) || 0,
          w: Math.max(8, Number(z?.w) || 32),
          h: Math.max(8, Number(z?.h) || 32),
          enabled: z?.enabled !== false,
        };
      })
    : [];
  const waypoints: PlanetWaypoint[] = Array.isArray(doc.waypoints)
    ? doc.waypoints.map((wp, idx) => ({
        id: typeof wp?.id === 'string' && wp.id ? wp.id : `wp_${idx + 1}`,
        name: typeof wp?.name === 'string' && wp.name ? wp.name : `路点 ${idx + 1}`,
        x: Number(wp?.x) || 0,
        y: Number(wp?.y) || 0,
      }))
    : [];
  return {
    zones,
    waypoints,
    imageFile: typeof doc.image_file === 'string' && doc.image_file ? doc.image_file : undefined,
  };
}

export interface PlanetRouteWorkbenchModalProps {
  open: boolean;
  onClose: () => void;
}

export function PlanetRouteWorkbenchModal({ open, onClose }: PlanetRouteWorkbenchModalProps) {
  const { t } = useTranslation();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const imgInputRef = useRef<HTMLInputElement | null>(null);
  const jsonInputRef = useRef<HTMLInputElement | null>(null);

  const imgRef = useRef<HTMLImageElement | null>(null);
  const imgBytesRef = useRef<Uint8Array | null>(null);
  const objectUrlRef = useRef<string | null>(null);
  const dragRef = useRef<DragState>(null);
  const spaceDownRef = useRef(false);
  const historyRef = useRef<Snapshot[]>([]);
  const viewRef = useRef({ scale: 1, ox: 0, oy: 0 });

  const [imageFile, setImageFile] = useState(DEFAULT_IMAGE_FILE);
  const [imageSize, setImageSize] = useState<[number, number]>([0, 0]);
  const [hasImage, setHasImage] = useState(false);
  const [zones, setZones] = useState<PlanetZone[]>([]);
  const [waypoints, setWaypoints] = useState<PlanetWaypoint[]>([]);
  const [tool, setTool] = useState<EditorTool>('select');
  const [selected, setSelected] = useState<Selection>(null);
  const [cursorInfo, setCursorInfo] = useState<string>('');
  const [zoomPct, setZoomPct] = useState(100);
  const [saving, setSaving] = useState(false);
  const [configDirLabel, setConfigDirLabel] = useState('config');
  const [isFullscreen, setIsFullscreen] = useState(() =>
    typeof window !== 'undefined' &&
    import.meta.env.DEV &&
    new URLSearchParams(window.location.search).get('preview') === 'planet',
  );
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const canDirectConfig = isTauri() || import.meta.env.DEV;

  const kindLabel = useMemo(
    () => ({
      harvest: t('planetWorkbench.kindHarvest'),
      water: t('planetWorkbench.kindWater'),
      chop: t('planetWorkbench.kindChop'),
      waypoint: t('planetWorkbench.kindWaypoint'),
    }),
    [t],
  );

  const pushSnapshot = useCallback(
    (z = zones, wps = waypoints, sel = selected) => {
      historyRef.current.push({
        zones: z.map((item) => ({ ...item })),
        waypoints: wps.map((item) => ({ ...item })),
        selected: sel ? { ...sel } : null,
      });
      if (historyRef.current.length > HISTORY_LIMIT) {
        historyRef.current.shift();
      }
    },
    [zones, waypoints, selected],
  );

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const cw = wrap.clientWidth;
    const ch = wrap.clientHeight;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.max(1, Math.round(cw * dpr));
      canvas.height = Math.max(1, Math.round(ch * dpr));
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const img = imgRef.current;
    if (!img) return;

    const { scale, ox, oy } = viewRef.current;
    ctx.save();
    ctx.translate(ox, oy);
    ctx.scale(scale, scale);
    ctx.drawImage(img, 0, 0);

    // Waypoint dashed route
    if (waypoints.length >= 2) {
      ctx.save();
      ctx.strokeStyle = KIND_STYLE.waypoint.color;
      ctx.lineWidth = 2.5 / scale;
      ctx.setLineDash([7 / scale, 5 / scale]);
      ctx.beginPath();
      waypoints.forEach((wp, idx) => {
        if (idx === 0) ctx.moveTo(wp.x, wp.y);
        else ctx.lineTo(wp.x, wp.y);
      });
      ctx.stroke();
      ctx.restore();
    }

    // Zones
    zones.forEach((z, idx) => {
      const style = KIND_STYLE[z.kind];
      const isSel = selected?.type === 'zone' && selected.index === idx;
      ctx.save();
      ctx.globalAlpha = z.enabled ? 1 : 0.35;
      ctx.fillStyle = style.fill;
      ctx.fillRect(z.x, z.y, z.w, z.h);
      ctx.strokeStyle = isSel ? '#ffffff' : style.color;
      ctx.lineWidth = (isSel ? 3 : 2) / scale;
      ctx.strokeRect(z.x, z.y, z.w, z.h);

      const fontSize = Math.max(11, 13 / scale);
      ctx.font = `bold ${fontSize}px sans-serif`;
      const tag = `${idx + 1}. ${z.name}`;
      const tw = ctx.measureText(tag).width + 10 / scale;
      const th = fontSize + 6 / scale;
      ctx.fillStyle = style.color;
      ctx.fillRect(z.x, Math.max(0, z.y - th), tw, th);
      ctx.fillStyle = '#0b0f17';
      ctx.fillText(tag, z.x + 5 / scale, Math.max(fontSize, z.y - 4 / scale));

      if (isSel) {
        const hs = 9 / scale;
        ctx.fillStyle = '#ffffff';
        ctx.strokeStyle = '#0f131a';
        ctx.lineWidth = 1.5 / scale;
        ctx.fillRect(z.x + z.w - hs / 2, z.y + z.h - hs / 2, hs, hs);
        ctx.strokeRect(z.x + z.w - hs / 2, z.y + z.h - hs / 2, hs, hs);
      }
      ctx.restore();
    });

    // Waypoints
    waypoints.forEach((wp, idx) => {
      const isSel = selected?.type === 'waypoint' && selected.index === idx;
      const r = 8 / scale;
      ctx.save();
      ctx.beginPath();
      ctx.arc(wp.x, wp.y, r, 0, Math.PI * 2);
      ctx.fillStyle = isSel ? '#ffffff' : KIND_STYLE.waypoint.color;
      ctx.fill();
      ctx.lineWidth = 2 / scale;
      ctx.strokeStyle = '#171c26';
      ctx.stroke();

      ctx.font = `bold ${Math.max(11, 12 / scale)}px sans-serif`;
      ctx.fillStyle = '#f3e8ff';
      ctx.fillText(`P${idx + 1}`, wp.x + 10 / scale, wp.y - 6 / scale);
      ctx.restore();
    });

    // Draft rect
    const drag = dragRef.current;
    if (drag && drag.mode === 'draw' && tool !== 'select' && tool !== 'waypoint') {
      const x = Math.min(drag.x0, drag.x1);
      const y = Math.min(drag.y0, drag.y1);
      const w = Math.abs(drag.x1 - drag.x0);
      const h = Math.abs(drag.y1 - drag.y0);
      const style = KIND_STYLE[tool];
      ctx.fillStyle = style.fill;
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = style.color;
      ctx.lineWidth = 2 / scale;
      ctx.strokeRect(x, y, w, h);
    }

    ctx.restore();
  }, [zones, waypoints, selected, tool]);

  const drawRef = useRef(draw);
  drawRef.current = draw;

  const resetView = useCallback(() => {
    const img = imgRef.current;
    const wrap = wrapRef.current;
    if (!img || !wrap) return;
    const cw = wrap.clientWidth;
    const ch = wrap.clientHeight;
    const scale = Math.max(0.15, Math.min((cw - 32) / img.naturalWidth, (ch - 32) / img.naturalHeight, 2));
    viewRef.current = {
      scale,
      ox: (cw - img.naturalWidth * scale) / 2,
      oy: (ch - img.naturalHeight * scale) / 2,
    };
    setZoomPct(Math.round(scale * 100));
    drawRef.current();
  }, []);

  const loadImageFromBytes = useCallback(
    (bytes: Uint8Array, name: string, keepExistingBytes = true) => {
      const copy = new Uint8Array(bytes);
      const blob = new Blob([copy], { type: name.toLowerCase().endsWith('.jpg') ? 'image/jpeg' : 'image/png' });
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
        objectUrlRef.current = url;
        imgRef.current = img;
        imgBytesRef.current = keepExistingBytes ? bytes : null;
        setImageFile(name);
        setImageSize([img.naturalWidth, img.naturalHeight]);
        setHasImage(true);
        requestAnimationFrame(() => resetView());
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        toast.error(t('planetWorkbench.loadImageFailed'));
      };
      img.src = url;
    },
    [resetView, t],
  );

  const loadFromDisk = useCallback(
    async (manual = false, isCancelled?: () => boolean) => {
      if (isTauri()) {
        try {
          const dir = await getConfigDir();
          if (isCancelled?.()) return;
          setConfigDirLabel(dir);
          const fs = await import('@tauri-apps/plugin-fs');
          const mapJsonPath = joinPath(dir, 'planet_map.json');
          let targetImageName = DEFAULT_IMAGE_FILE;
          let loadedJson = false;
          if (await fs.exists(mapJsonPath)) {
            const text = await fs.readTextFile(mapJsonPath);
            if (isCancelled?.()) return;
            const parsed = normalizeDoc(JSON.parse(text));
            setZones(parsed.zones);
            setWaypoints(parsed.waypoints);
            setSelected(null);
            historyRef.current = [];
            loadedJson = true;
            if (parsed.imageFile) targetImageName = parsed.imageFile;
          }
          const imgPath = joinPath(dir, targetImageName);
          const fallbackImgPath = joinPath(dir, DEFAULT_IMAGE_FILE);
          const resolvedImg = (await fs.exists(imgPath))
            ? imgPath
            : (await fs.exists(fallbackImgPath))
              ? fallbackImgPath
              : null;
          if (resolvedImg && !isCancelled?.()) {
            const bytes = await fs.readFile(resolvedImg);
            if (!isCancelled?.()) {
              loadImageFromBytes(bytes, targetImageName, false);
              if (manual) {
                toast.success(t('planetWorkbench.reloadSuccess'));
              }
            }
          } else if (manual) {
            toast.info(
              loadedJson ? t('planetWorkbench.reloadImageMissing') : t('planetWorkbench.emptyDesc'),
            );
          }
        } catch (err) {
          console.error('[PlanetWorkbench] auto-load failed:', err);
          if (manual) {
            toast.error(err instanceof Error ? err.message : t('planetWorkbench.loadImageFailed'));
          }
        }
        return;
      }

      if (!import.meta.env.DEV) return;
      try {
        const infoRes = await fetch('/api/planet-dev/info');
        if (infoRes.ok) {
          const info = (await infoRes.json()) as { dir?: string };
          if (!isCancelled?.() && info.dir) setConfigDirLabel(info.dir);
        }
        let targetImageName = DEFAULT_IMAGE_FILE;
        let loadedJson = false;
        const mapRes = await fetch('/api/planet-dev/map');
        if (mapRes.ok) {
          const parsed = normalizeDoc(await mapRes.json());
          if (isCancelled?.()) return;
          setZones(parsed.zones);
          setWaypoints(parsed.waypoints);
          setSelected(null);
          historyRef.current = [];
          loadedJson = true;
          if (parsed.imageFile) targetImageName = parsed.imageFile;
        }
        let imgRes = await fetch(`/api/planet-dev/image?file=${encodeURIComponent(targetImageName)}`);
        if (!imgRes.ok && targetImageName !== DEFAULT_IMAGE_FILE) {
          imgRes = await fetch(`/api/planet-dev/image?file=${encodeURIComponent(DEFAULT_IMAGE_FILE)}`);
        }
        if (imgRes.ok && !isCancelled?.()) {
          const bytes = new Uint8Array(await imgRes.arrayBuffer());
          if (!isCancelled?.()) {
            loadImageFromBytes(bytes, targetImageName, false);
            if (manual) {
              toast.success(t('planetWorkbench.reloadSuccess'));
            }
          }
        } else if (manual) {
          toast.info(
            loadedJson ? t('planetWorkbench.reloadImageMissing') : t('planetWorkbench.emptyDesc'),
          );
        }
      } catch (err) {
        console.error('[PlanetWorkbench] dev-bridge load failed:', err);
        if (manual) {
          toast.error(err instanceof Error ? err.message : t('planetWorkbench.loadImageFailed'));
        }
      }
    },
    [loadImageFromBytes, t],
  );

  const loadFromDiskRef = useRef(loadFromDisk);
  loadFromDiskRef.current = loadFromDisk;

  // Auto-load config/planet_map.json & config/planet_panorama.png on open in Tauri or DEV browser bridge
  useEffect(() => {
    if (!open || (!isTauri() && !import.meta.env.DEV)) return;
    let cancelled = false;
    void loadFromDiskRef.current(false, () => cancelled);
    return () => {
      cancelled = true;
    };
  }, [open]);

  useEffect(() => {
    if (!open) return;
    draw();
  }, [open, draw, isFullscreen, sidebarOpen]);

  useEffect(() => {
    if (!open) return;
    const onResize = () => drawRef.current();
    window.addEventListener('resize', onResize);
    const wrap = wrapRef.current;
    let observer: ResizeObserver | null = null;
    if (wrap && typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(() => {
        requestAnimationFrame(() => drawRef.current());
      });
      observer.observe(wrap);
    }
    return () => {
      window.removeEventListener('resize', onResize);
      observer?.disconnect();
    };
  }, [open]);

  const handleUndo = useCallback(() => {
    const prev = historyRef.current.pop();
    if (!prev) return;
    setZones(prev.zones);
    setWaypoints(prev.waypoints);
    setSelected(prev.selected);
  }, []);

  const handleDeleteSelected = useCallback(() => {
    if (!selected) return;
    pushSnapshot();
    if (selected.type === 'zone') {
      setZones((prev) => prev.filter((_, idx) => idx !== selected.index));
    } else {
      setWaypoints((prev) => prev.filter((_, idx) => idx !== selected.index));
    }
    setSelected(null);
  }, [selected, pushSnapshot]);

  // Keyboard shortcuts while modal is open
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onClose();
        return;
      }
      const tag = (event.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (event.code === 'Space') {
        spaceDownRef.current = true;
        return;
      }
      const low = event.key.toLowerCase();
      if (low === 'v') setTool('select');
      else if (event.key === '1') setTool('harvest');
      else if (event.key === '2') setTool('water');
      else if (event.key === '3') setTool('chop');
      else if (event.key === '4') setTool('waypoint');
      else if ((event.ctrlKey || event.metaKey) && low === 'z') {
        event.preventDefault();
        handleUndo();
      } else if (event.key === 'Delete' || event.key === 'Backspace') {
        event.preventDefault();
        handleDeleteSelected();
      }
    };
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.code === 'Space') spaceDownRef.current = false;
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [open, onClose, handleUndo, handleDeleteSelected]);

  useEffect(() => {
    return () => {
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
        objectUrlRef.current = null;
      }
    };
  }, []);

  const screenToImage = (sx: number, sy: number) => {
    const { scale, ox, oy } = viewRef.current;
    return { x: (sx - ox) / scale, y: (sy - oy) / scale };
  };

  const hitTest = (ix: number, iy: number): { type: 'zone_resize' | 'zone' | 'waypoint'; index: number } | null => {
    const scale = viewRef.current.scale;
    if (selected?.type === 'zone') {
      const z = zones[selected.index];
      if (z) {
        const tol = 10 / scale;
        if (Math.abs(ix - (z.x + z.w)) <= tol && Math.abs(iy - (z.y + z.h)) <= tol) {
          return { type: 'zone_resize', index: selected.index };
        }
      }
    }
    const wpTol = 11 / scale;
    for (let i = waypoints.length - 1; i >= 0; i--) {
      if (Math.hypot(ix - waypoints[i].x, iy - waypoints[i].y) <= wpTol) {
        return { type: 'waypoint', index: i };
      }
    }
    for (let i = zones.length - 1; i >= 0; i--) {
      const z = zones[i];
      if (ix >= z.x && ix <= z.x + z.w && iy >= z.y && iy <= z.y + z.h) {
        return { type: 'zone', index: i };
      }
    }
    return null;
  };

  const handleWheel = (event: ReactWheelEvent<HTMLCanvasElement>) => {
    if (!imgRef.current || !canvasRef.current) return;
    event.preventDefault();
    const rect = canvasRef.current.getBoundingClientRect();
    const sx = event.clientX - rect.left;
    const sy = event.clientY - rect.top;
    const factor = event.deltaY < 0 ? 1.12 : 1 / 1.12;
    const prev = viewRef.current;
    const nextScale = Math.min(6, Math.max(0.15, prev.scale * factor));
    viewRef.current = {
      scale: nextScale,
      ox: sx - (sx - prev.ox) * (nextScale / prev.scale),
      oy: sy - (sy - prev.oy) * (nextScale / prev.scale),
    };
    setZoomPct(Math.round(nextScale * 100));
    draw();
  };

  const handlePointerDown = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!imgRef.current || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const sx = event.clientX - rect.left;
    const sy = event.clientY - rect.top;
    const pt = screenToImage(sx, sy);

    if (event.button === 2 || event.button === 1 || (event.button === 0 && spaceDownRef.current)) {
      event.currentTarget.setPointerCapture(event.pointerId);
      dragRef.current = { mode: 'pan', sx, sy, ox: viewRef.current.ox, oy: viewRef.current.oy };
      return;
    }
    if (event.button !== 0) return;

    if (tool === 'select') {
      const hit = hitTest(pt.x, pt.y);
      if (!hit) {
        setSelected(null);
        event.currentTarget.setPointerCapture(event.pointerId);
        dragRef.current = { mode: 'pan', sx, sy, ox: viewRef.current.ox, oy: viewRef.current.oy };
        return;
      }
      event.currentTarget.setPointerCapture(event.pointerId);
      if (hit.type === 'zone_resize') {
        pushSnapshot();
        const z = zones[hit.index];
        dragRef.current = { mode: 'resize', index: hit.index, x0: z.x, y0: z.y };
      } else if (hit.type === 'zone') {
        pushSnapshot();
        const z = zones[hit.index];
        setSelected({ type: 'zone', index: hit.index });
        dragRef.current = { mode: 'move_zone', index: hit.index, dx: pt.x - z.x, dy: pt.y - z.y };
      } else {
        pushSnapshot();
        const wp = waypoints[hit.index];
        setSelected({ type: 'waypoint', index: hit.index });
        dragRef.current = { mode: 'move_wp', index: hit.index, dx: pt.x - wp.x, dy: pt.y - wp.y };
      }
    } else if (tool === 'waypoint') {
      pushSnapshot();
      const next: PlanetWaypoint = {
        id: `wp_${Date.now()}`,
        name: `${t('planetWorkbench.kindWaypoint')} ${waypoints.length + 1}`,
        x: Math.round(pt.x),
        y: Math.round(pt.y),
      };
      const nextIdx = waypoints.length;
      setWaypoints((prev) => [...prev, next]);
      setSelected({ type: 'waypoint', index: nextIdx });
    } else {
      event.currentTarget.setPointerCapture(event.pointerId);
      dragRef.current = { mode: 'draw', x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y };
      drawRef.current();
    }
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const sx = event.clientX - rect.left;
    const sy = event.clientY - rect.top;
    const pt = screenToImage(sx, sy);

    const drag = dragRef.current;
    if (!drag) {
      if (imgRef.current) {
        setCursorInfo(`(${Math.round(pt.x)}, ${Math.round(pt.y)})`);
      }
      return;
    }
    if (drag.mode === 'pan') {
      viewRef.current = {
        ...viewRef.current,
        ox: drag.ox + (sx - drag.sx),
        oy: drag.oy + (sy - drag.sy),
      };
      drawRef.current();
    } else if (drag.mode === 'draw') {
      drag.x1 = pt.x;
      drag.y1 = pt.y;
      drawRef.current();
    } else if (drag.mode === 'move_zone') {
      setZones((prev) =>
        prev.map((z, idx) =>
          idx === drag.index ? { ...z, x: Math.round(pt.x - drag.dx), y: Math.round(pt.y - drag.dy) } : z,
        ),
      );
    } else if (drag.mode === 'resize') {
      setZones((prev) =>
        prev.map((z, idx) =>
          idx === drag.index
            ? { ...z, w: Math.max(12, Math.round(pt.x - drag.x0)), h: Math.max(12, Math.round(pt.y - drag.y0)) }
            : z,
        ),
      );
    } else if (drag.mode === 'move_wp') {
      setWaypoints((prev) =>
        prev.map((wp, idx) =>
          idx === drag.index ? { ...wp, x: Math.round(pt.x - drag.dx), y: Math.round(pt.y - drag.dy) } : wp,
        ),
      );
    }
  };

  const handlePointerUp = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    const drag = dragRef.current;
    if (!drag) return;
    dragRef.current = null;
    if (drag.mode === 'draw' && tool !== 'select' && tool !== 'waypoint') {
      const x = Math.round(Math.min(drag.x0, drag.x1));
      const y = Math.round(Math.min(drag.y0, drag.y1));
      const w = Math.round(Math.abs(drag.x1 - drag.x0));
      const h = Math.round(Math.abs(drag.y1 - drag.y0));
      if (w >= 10 && h >= 10) {
        pushSnapshot();
        const count = zones.filter((z) => z.kind === tool).length + 1;
        const next: PlanetZone = {
          id: `zone_${Date.now()}`,
          name: `${kindLabel[tool]} ${count}`,
          kind: tool,
          x,
          y,
          w,
          h,
          enabled: true,
        };
        const nextIdx = zones.length;
        setZones((prev) => [...prev, next]);
        setSelected({ type: 'zone', index: nextIdx });
      }
      drawRef.current();
    }
  };

  const handleImportImageFile = async (file?: File | null) => {
    if (!file) return;
    const buffer = await file.arrayBuffer();
    loadImageFromBytes(new Uint8Array(buffer), DEFAULT_IMAGE_FILE, true);
  };

  const handleImportJsonFile = async (file?: File | null) => {
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = normalizeDoc(JSON.parse(text));
      pushSnapshot();
      setZones(parsed.zones);
      setWaypoints(parsed.waypoints);
      setSelected(null);
      toast.success(t('planetWorkbench.importJsonSuccess', { zones: parsed.zones.length, waypoints: parsed.waypoints.length }));
    } catch {
      toast.error(t('planetWorkbench.importJsonFailed'));
    }
  };

  const handleDrop = async (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    const files = Array.from(event.dataTransfer.files);
    for (const file of files) {
      if (file.name.toLowerCase().endsWith('.json')) {
        await handleImportJsonFile(file);
      } else if (file.type.startsWith('image/')) {
        await handleImportImageFile(file);
      }
    }
  };

  const handleSave = async () => {
    const doc: PlanetMapDocument = {
      version: 1,
      image_file: imageFile || DEFAULT_IMAGE_FILE,
      image_size: imageSize,
      zones: zones.map((z) => ({
        ...z,
        x: Math.round(z.x),
        y: Math.round(z.y),
        w: Math.round(z.w),
        h: Math.round(z.h),
      })),
      waypoints: waypoints.map((wp) => ({
        ...wp,
        x: Math.round(wp.x),
        y: Math.round(wp.y),
      })),
    };
    const jsonText = `${JSON.stringify(doc, null, 2)}\n`;

    if (isTauri()) {
      setSaving(true);
      try {
        const dir = await getConfigDir();
        const fs = await import('@tauri-apps/plugin-fs');
        await fs.mkdir(dir, { recursive: true });
        await fs.writeTextFile(joinPath(dir, 'planet_map.json'), jsonText);
        if (imgBytesRef.current) {
          await fs.writeFile(joinPath(dir, doc.image_file), imgBytesRef.current);
          imgBytesRef.current = null;
        }
        toast.success(t('planetWorkbench.saveTauriSuccess', { path: joinPath(dir, 'planet_map.json') }));
      } catch (err) {
        toast.error(err instanceof Error ? err.message : t('planetWorkbench.saveFailed'));
      } finally {
        setSaving(false);
      }
      return;
    }

    if (import.meta.env.DEV) {
      setSaving(true);
      try {
        let imageBase64: string | undefined;
        if (imgBytesRef.current) {
          let bin = '';
          const chunk = 0x8000;
          for (let i = 0; i < imgBytesRef.current.length; i += chunk) {
            bin += String.fromCharCode(...imgBytesRef.current.subarray(i, i + chunk));
          }
          imageBase64 = btoa(bin);
        }
        const res = await fetch('/api/planet-dev/save', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            jsonText,
            imageFile: doc.image_file,
            imageBase64,
          }),
        });
        if (res.ok) {
          const data = (await res.json()) as { path?: string };
          imgBytesRef.current = null;
          toast.success(t('planetWorkbench.saveTauriSuccess', { path: data.path ?? 'config/planet_map.json' }));
          return;
        }
      } catch {
        // Fallback to browser file download when DEV server bridge is unavailable.
      } finally {
        setSaving(false);
      }
    }

    const blob = new Blob([jsonText], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'planet_map.json';
    link.click();
    URL.revokeObjectURL(url);
    toast.success(t('planetWorkbench.exportWebSuccess'));
  };

  const moveSelected = (delta: -1 | 1) => {
    if (!selected) return;
    if (selected.type === 'zone') {
      const target = selected.index + delta;
      if (target < 0 || target >= zones.length) return;
      pushSnapshot();
      setZones((prev) => {
        const next = [...prev];
        [next[selected.index], next[target]] = [next[target], next[selected.index]];
        return next;
      });
      setSelected({ type: 'zone', index: target });
    } else {
      const target = selected.index + delta;
      if (target < 0 || target >= waypoints.length) return;
      pushSnapshot();
      setWaypoints((prev) => {
        const next = [...prev];
        [next[selected.index], next[target]] = [next[target], next[selected.index]];
        return next;
      });
      setSelected({ type: 'waypoint', index: target });
    }
  };

  if (!open) return null;

  const selectedZone = selected?.type === 'zone' ? zones[selected.index] ?? null : null;
  const selectedWaypoint = selected?.type === 'waypoint' ? waypoints[selected.index] ?? null : null;

  const toolButtons: Array<{ id: EditorTool; label: string; icon: typeof MousePointer2; dot?: string }> = [
    { id: 'select', label: `${t('planetWorkbench.toolSelect')} (V)`, icon: MousePointer2 },
    { id: 'harvest', label: `${t('planetWorkbench.kindHarvest')} (1)`, icon: Sprout, dot: KIND_STYLE.harvest.color },
    { id: 'water', label: `${t('planetWorkbench.kindWater')} (2)`, icon: Droplets, dot: KIND_STYLE.water.color },
    { id: 'chop', label: `${t('planetWorkbench.kindChop')} (3)`, icon: Trees, dot: KIND_STYLE.chop.color },
    { id: 'waypoint', label: `${t('planetWorkbench.kindWaypoint')} (4)`, icon: Navigation, dot: KIND_STYLE.waypoint.color },
  ];

  const toggleFullscreen = async () => {
    setIsFullscreen((prev) => !prev);
    if (isTauri()) {
      try {
        const { getCurrentWindow } = await import('@tauri-apps/api/window');
        await getCurrentWindow().toggleMaximize();
      } catch {
        // Ignore window maximize errors
      }
    }
  };

  return createPortal(
    <div
      className={clsx(
        'fixed inset-0 z-[130] flex items-center justify-center bg-black/60 backdrop-blur-[3px]',
        isFullscreen ? 'p-0' : 'p-4 sm:p-6',
      )}
      onMouseDown={(e) => {
        if (!isFullscreen && e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className={clsx(
          'flex flex-col overflow-hidden border border-border bg-bg-secondary shadow-2xl',
          isFullscreen ? 'h-screen w-screen rounded-none border-0' : 'h-[88vh] w-full max-w-6xl rounded-2xl',
        )}
      >
        {/* 顶部标题栏 */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border bg-bg-secondary px-5 py-3.5">
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-accent/25 bg-accent/15 text-accent">
              <MapIcon className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <h2 className="text-base font-bold tracking-tight text-text-primary truncate">
                {t('planetWorkbench.title')}
              </h2>
              <p className="text-xs text-text-secondary truncate">
                {t('planetWorkbench.subtitle')}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={imgInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e: ChangeEvent<HTMLInputElement>) => {
                void handleImportImageFile(e.target.files?.[0]);
                e.target.value = '';
              }}
            />
            <input
              ref={jsonInputRef}
              type="file"
              accept=".json,application/json"
              className="hidden"
              onChange={(e: ChangeEvent<HTMLInputElement>) => {
                void handleImportJsonFile(e.target.files?.[0]);
                e.target.value = '';
              }}
            />
            {canDirectConfig ? (
              <button
                type="button"
                onClick={() => void loadFromDisk(true)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-bg-primary px-3 py-1.5 text-xs font-medium text-text-primary hover:bg-bg-hover"
              >
                <RefreshCw className="h-3.5 w-3.5 text-accent" />
                {t('planetWorkbench.reloadConfig')}
              </button>
            ) : null}
            <button
              type="button"
              onClick={() => imgInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-bg-primary px-3 py-1.5 text-xs font-medium text-text-primary hover:bg-bg-hover"
            >
              <Upload className="h-3.5 w-3.5 text-accent" />
              {t('planetWorkbench.importImage')}
            </button>
            <button
              type="button"
              onClick={() => jsonInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-bg-primary px-3 py-1.5 text-xs font-medium text-text-primary hover:bg-bg-hover"
            >
              <FolderOpen className="h-3.5 w-3.5 text-accent" />
              {t('planetWorkbench.importJson')}
            </button>
            <button
              type="button"
              disabled={saving}
              onClick={() => void handleSave()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3.5 py-1.5 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-60"
            >
              <Save className="h-3.5 w-3.5" />
              {canDirectConfig ? t('planetWorkbench.saveConfig') : t('planetWorkbench.exportJson')}
            </button>
            <button
              type="button"
              onClick={() => void toggleFullscreen()}
              title={isFullscreen ? t('planetWorkbench.exitFullscreen') : t('planetWorkbench.fullscreen')}
              className="flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-bg-primary text-text-secondary hover:bg-bg-hover hover:text-text-primary"
            >
              {isFullscreen ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
            </button>
            <button
              type="button"
              onClick={() => setSidebarOpen((prev) => !prev)}
              title={t('planetWorkbench.toggleSidebar')}
              className="flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-bg-primary text-text-secondary hover:bg-bg-hover hover:text-text-primary"
            >
              {sidebarOpen ? <PanelRightClose className="h-4 w-4" /> : <PanelRightOpen className="h-4 w-4" />}
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label={t('common.close')}
              className="flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-bg-primary text-text-secondary hover:bg-bg-hover hover:text-text-primary"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* 工具栏 */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border bg-bg-tertiary/45 px-4 py-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {toolButtons.map((item) => {
              const Icon = item.icon;
              const active = tool === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setTool(item.id)}
                  className={clsx(
                    'inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors',
                    active
                      ? 'border-accent bg-accent/15 text-accent'
                      : 'border-border bg-bg-secondary text-text-primary hover:bg-bg-hover',
                  )}
                >
                  {item.dot ? (
                    <span className="h-2 w-2 rounded-full" style={{ backgroundColor: item.dot }} />
                  ) : null}
                  <Icon className="h-3.5 w-3.5" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={handleUndo}
              className="inline-flex items-center gap-1 rounded-lg border border-border bg-bg-secondary px-2.5 py-1 text-xs text-text-primary hover:bg-bg-hover"
            >
              <Undo2 className="h-3.5 w-3.5" />
              {t('planetWorkbench.undo')}
            </button>
            <button
              type="button"
              onClick={resetView}
              className="inline-flex items-center gap-1 rounded-lg border border-border bg-bg-secondary px-2.5 py-1 text-xs text-text-primary hover:bg-bg-hover"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              {t('planetWorkbench.resetView')}
            </button>
          </div>
        </div>

        {/* 主体区：画布 + 右侧属性与列表 */}
        <div className="flex flex-1 min-h-0">
          <div
            ref={wrapRef}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => void handleDrop(e)}
            className="relative flex-1 overflow-hidden bg-bg-primary"
          >
            <canvas
              ref={canvasRef}
              onWheel={handleWheel}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerCancel={handlePointerUp}
              onContextMenu={(e) => e.preventDefault()}
              className={clsx('block h-full w-full touch-none select-none', tool === 'select' ? 'cursor-default' : 'cursor-crosshair')}
            />
            {hasImage && (
              <div className="pointer-events-none absolute top-3 left-3 rounded-md border border-border/80 bg-bg-secondary/90 px-2.5 py-1 text-[11px] text-text-secondary">
                {tool === 'select'
                  ? t('planetWorkbench.selectHint')
                  : tool === 'waypoint'
                    ? t('planetWorkbench.waypointHint')
                    : t('planetWorkbench.drawHint')}
              </div>
            )}
            {!hasImage && (
              <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
                <MapIcon className="mb-3 h-10 w-10 text-text-secondary/50" />
                <p className="text-sm font-semibold text-text-primary">
                  {t('planetWorkbench.emptyTitle')}
                </p>
                <p className="mt-1.5 max-w-md text-xs leading-relaxed text-text-secondary">
                  {t('planetWorkbench.emptyDesc')}
                </p>
                <p className="mt-2 max-w-lg rounded-md border border-border/70 bg-bg-secondary/80 px-2.5 py-1 font-mono text-[11px] text-text-secondary/90">
                  {t('planetWorkbench.emptyPathHint', { dir: configDirLabel })}
                </p>
              </div>
            )}
            <div className="pointer-events-none absolute bottom-3 left-3 rounded-md border border-border bg-bg-secondary/90 px-2.5 py-1 text-[11px] text-text-secondary">
              {hasImage ? `${imageFile} (${imageSize[0]}×${imageSize[1]}) · ${zoomPct}%` : t('planetWorkbench.noImage')}
              {cursorInfo ? ` · ${cursorInfo}` : ''}
            </div>
          </div>

          {sidebarOpen ? (
          <aside className="flex w-80 shrink-0 flex-col border-l border-border bg-bg-secondary">
            <div className="border-b border-border p-3.5 space-y-2.5">
              <div className="text-xs font-semibold uppercase tracking-wide text-text-secondary">
                {t('planetWorkbench.inspectorTitle')}
              </div>
              {!selectedZone && !selectedWaypoint ? (
                <p className="text-xs text-text-secondary">{t('planetWorkbench.inspectorEmpty')}</p>
              ) : (
                <div className="space-y-2.5 text-xs">
                  <label className="block space-y-1">
                    <span className="text-text-secondary">{t('planetWorkbench.fieldName')}</span>
                    <input
                      type="text"
                      value={selectedZone ? selectedZone.name : selectedWaypoint?.name ?? ''}
                      onChange={(e) => {
                        const val = e.target.value;
                        if (selected?.type === 'zone') {
                          setZones((prev) =>
                            prev.map((z, idx) => (idx === selected.index ? { ...z, name: val } : z)),
                          );
                        } else if (selected?.type === 'waypoint') {
                          setWaypoints((prev) =>
                            prev.map((wp, idx) => (idx === selected.index ? { ...wp, name: val } : wp)),
                          );
                        }
                      }}
                      className="w-full rounded-lg border border-border bg-bg-primary px-2.5 py-1.5 text-xs text-text-primary outline-none focus:border-accent"
                    />
                  </label>

                  {selectedZone && selected?.type === 'zone' && (
                    <>
                      <label className="block space-y-1">
                        <span className="text-text-secondary">{t('planetWorkbench.fieldKind')}</span>
                        <select
                          value={selectedZone.kind}
                          onChange={(e) => {
                            const nextKind = e.target.value as PlanetZoneKind;
                            pushSnapshot();
                            setZones((prev) =>
                              prev.map((z, idx) => (idx === selected.index ? { ...z, kind: nextKind } : z)),
                            );
                          }}
                          className="w-full rounded-lg border border-border bg-bg-primary px-2.5 py-1.5 text-xs text-text-primary outline-none focus:border-accent"
                        >
                          <option value="harvest">{t('planetWorkbench.kindHarvest')}</option>
                          <option value="water">{t('planetWorkbench.kindWater')}</option>
                          <option value="chop">{t('planetWorkbench.kindChop')}</option>
                        </select>
                      </label>
                      <label className="flex cursor-pointer items-center gap-2 text-text-primary">
                        <input
                          type="checkbox"
                          checked={selectedZone.enabled}
                          onChange={(e) => {
                            const enabled = e.target.checked;
                            pushSnapshot();
                            setZones((prev) =>
                              prev.map((z, idx) => (idx === selected.index ? { ...z, enabled } : z)),
                            );
                          }}
                        />
                        <span>{t('planetWorkbench.fieldEnabled')}</span>
                      </label>
                    </>
                  )}

                  <div className="flex items-center gap-1.5 pt-1">
                    <button
                      type="button"
                      onClick={() => moveSelected(-1)}
                      className="inline-flex flex-1 items-center justify-center gap-1 rounded-lg border border-border bg-bg-primary py-1 text-text-primary hover:bg-bg-hover"
                    >
                      <ArrowUp className="h-3.5 w-3.5" />
                      {t('planetWorkbench.moveUp')}
                    </button>
                    <button
                      type="button"
                      onClick={() => moveSelected(1)}
                      className="inline-flex flex-1 items-center justify-center gap-1 rounded-lg border border-border bg-bg-primary py-1 text-text-primary hover:bg-bg-hover"
                    >
                      <ArrowDown className="h-3.5 w-3.5" />
                      {t('planetWorkbench.moveDown')}
                    </button>
                    <button
                      type="button"
                      onClick={handleDeleteSelected}
                      className="inline-flex items-center justify-center gap-1 rounded-lg border border-red-500/40 bg-red-500/10 px-2.5 py-1 text-red-400 hover:bg-red-500/20"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              )}
            </div>

            <div className="flex items-center justify-between px-3.5 pt-2.5 pb-1.5 text-xs text-text-secondary">
              <span>{t('planetWorkbench.listHeader', { zones: zones.length, waypoints: waypoints.length })}</span>
              {(zones.length > 0 || waypoints.length > 0) && (
                <button
                  type="button"
                  onClick={() => {
                    pushSnapshot();
                    setZones([]);
                    setWaypoints([]);
                    setSelected(null);
                  }}
                  className="text-[11px] text-text-secondary hover:text-text-primary"
                >
                  {t('planetWorkbench.clearAll')}
                </button>
              )}
            </div>

            <div className="flex-1 overflow-y-auto px-3 pb-3 space-y-1.5">
              {zones.map((z, idx) => {
                const isSel = selected?.type === 'zone' && selected.index === idx;
                return (
                  <button
                    key={z.id}
                    type="button"
                    onClick={() => setSelected({ type: 'zone', index: idx })}
                    className={clsx(
                      'flex w-full items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left text-xs transition-colors',
                      isSel
                        ? 'border-accent bg-accent/15 text-text-primary'
                        : 'border-border/60 bg-bg-primary/60 text-text-primary hover:bg-bg-hover',
                    )}
                  >
                    <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ backgroundColor: KIND_STYLE[z.kind].color }} />
                    <div className="min-w-0 flex-1">
                      <div className="truncate font-medium">
                        {idx + 1}. {z.name}
                      </div>
                      <div className="truncate text-[11px] text-text-secondary">
                        {kindLabel[z.kind]} · {z.w}×{z.h}
                        {!z.enabled ? ` · ${t('planetWorkbench.disabledTag')}` : ''}
                      </div>
                    </div>
                  </button>
                );
              })}

              {waypoints.map((wp, idx) => {
                const isSel = selected?.type === 'waypoint' && selected.index === idx;
                return (
                  <button
                    key={wp.id}
                    type="button"
                    onClick={() => setSelected({ type: 'waypoint', index: idx })}
                    className={clsx(
                      'flex w-full items-center gap-2 rounded-lg border px-2.5 py-1.5 text-left text-xs transition-colors',
                      isSel
                        ? 'border-accent bg-accent/15 text-text-primary'
                        : 'border-border/60 bg-bg-primary/60 text-text-primary hover:bg-bg-hover',
                    )}
                  >
                    <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ backgroundColor: KIND_STYLE.waypoint.color }} />
                    <div className="min-w-0 flex-1">
                      <div className="truncate font-medium">
                        P{idx + 1}. {wp.name}
                      </div>
                      <div className="truncate text-[11px] text-text-secondary">
                        {t('planetWorkbench.kindWaypoint')} · ({wp.x}, {wp.y})
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>

            <div className="border-t border-border bg-bg-tertiary/40 px-3.5 py-2.5 text-[11px] leading-relaxed text-text-secondary">
              {t('planetWorkbench.footerHint', { dir: configDirLabel })}
            </div>
          </aside>
          ) : null}
        </div>
      </div>
    </div>,
    document.body,
  );
}
