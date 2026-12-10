import { useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import {
  ChefHat,
  ChevronRight,
  Clock,
  Flower2,
  Map as MapIcon,
  SlidersHorizontal,
  Sparkles,
  Sprout,
  Store,
} from 'lucide-react';
import {
  cropMarketWindowInfo,
  nextDailyResetCountdown,
  petitServerDayKey,
} from '@/stores/accountStateStore';
import { useAppStore } from '@/stores/appStore';
import {
  getExplorationStatusLabel,
  setExplorationEnabled,
  useExplorationStore,
} from '@/services/explorationService';
import { explorationFeatures } from '@/types/exploration';
import { isTauri } from '@/utils/paths';
import type { FlowerColorId, FlowerFamilyId } from '@/utils/flowerHybrid';
import { CookingWorkbenchModal } from './CookingWorkbenchModal';
import { CropWorkbenchModal, type CropWorkbenchTab } from './CropWorkbenchModal';
import { FlowerWorkbenchModal } from './FlowerWorkbenchModal';
import { PlanetRouteWorkbenchModal } from './PlanetRouteWorkbenchModal';
import { ASSIST_ITEMS, ResidentAssistModal } from './ResidentAssistModal';
import { SwitchTrack } from './ui/SwitchTrack';

export interface AccountStatusActionsProps {
  compact?: boolean;
}

export function AccountStatusActions({ compact = false }: AccountStatusActionsProps) {
  const { t } = useTranslation();
  const rawDialogueHotkey = useAppStore((state) => state.hotkeys?.toggleDialogue || 'F9');
  const explorationSettings = useAppStore((state) => state.explorationSettings);
  const dialogueHotkey =
    rawDialogueHotkey === 'MouseX1'
      ? t('mouseKey.x1')
      : rawDialogueHotkey === 'MouseX2'
        ? t('mouseKey.x2')
        : rawDialogueHotkey === 'MouseMiddle'
          ? t('mouseKey.middle')
          : rawDialogueHotkey;
  const { enabled: assistEnabled, status: assistStatus, error: assistError } = useExplorationStore();
  const [now, setNow] = useState(() => Date.now());
  const [assistModalOpen, setAssistModalOpen] = useState(false);
  const [flowerOpen, setFlowerOpen] = useState(false);
  const [flowerJumpTarget, setFlowerJumpTarget] = useState<{
    family: FlowerFamilyId;
    color: FlowerColorId;
  } | null>(null);
  const [cropOpen, setCropOpen] = useState(false);
  const [cropInitialTab, setCropInitialTab] = useState<CropWorkbenchTab>('radiant');
  const [cookingOpen, setCookingOpen] = useState(false);
  const [planetRouteOpen, setPlanetRouteOpen] = useState(false);

  const openCropWorkbench = (tab: CropWorkbenchTab = 'radiant') => {
    setCropInitialTab(tab);
    setCropOpen(true);
  };

  const handleJumpToFlower = (family: FlowerFamilyId, color: FlowerColorId) => {
    setCropOpen(false);
    setFlowerJumpTarget({ family, color });
    setFlowerOpen(true);
  };

  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 30000);
    return () => window.clearInterval(timer);
  }, []);

  const dayKey = petitServerDayKey(now);
  const resetCountdown = nextDailyResetCountdown(now);
  const market = cropMarketWindowInfo(now);
  const marketNextClock = market.nextLabel.split(' ')[0] || '';

  const enabledItems = useMemo(
    () => ASSIST_ITEMS.filter((item) => !!explorationSettings[item.key]),
    [explorationSettings],
  );
  const selectedCount = enabledItems.length;
  const totalCount = ASSIST_ITEMS.length;

  // 总开关：一键启停所有已勾选的常驻辅助项（保留子项配置）
  const handleToggleMaster = (next: boolean) => {
    if (!next) {
      setExplorationEnabled(false);
      return;
    }
    const store = useAppStore.getState();
    const hasAny = explorationFeatures.some(({ key }) => !!store.explorationSettings[key]);
    if (!hasAny) {
      // 未勾选任何项目时打开二级管理菜单引导勾选
      setAssistModalOpen(true);
      return;
    }
    setExplorationEnabled(true);
  };

  if (compact) {
    return (
      <div className="flex items-center gap-1.5 px-1">
        <span
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg-secondary px-2.5 py-1 text-xs text-text-secondary tabular-nums"
          title={t('quickAssist.resetTooltip', { dayKey, countdown: resetCountdown })}
        >
          <Clock className="h-3.5 w-3.5 text-accent" />
          {t('quickAssist.resetCompact', { countdown: resetCountdown })}
        </span>
        <button
          type="button"
          onClick={() => {
            setFlowerJumpTarget(null);
            setFlowerOpen(true);
          }}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg-secondary px-2.5 py-1 text-xs font-medium text-text-primary transition-colors hover:border-accent/40 hover:bg-accent/10 hover:text-accent"
          title={t('quickAssist.flowerWorkbenchTooltip')}
        >
          <Flower2 className="h-3.5 w-3.5 text-accent" />
          {t('quickAssist.flowerWorkbenchShort')}
        </button>
        <button
          type="button"
          onClick={() => openCropWorkbench('radiant')}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg-secondary px-2.5 py-1 text-xs font-medium text-text-primary transition-colors hover:border-accent/40 hover:bg-accent/10 hover:text-accent"
          title={t('quickAssist.cropWorkbenchTooltip')}
        >
          <Sprout className="h-3.5 w-3.5 text-accent" />
          {t('quickAssist.cropWorkbenchShort')}
        </button>
        <button
          type="button"
          onClick={() => setCookingOpen(true)}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg-secondary px-2.5 py-1 text-xs font-medium text-text-primary transition-colors hover:border-accent/40 hover:bg-accent/10 hover:text-accent"
          title={t('quickAssist.cookingWorkbenchTooltip')}
        >
          <ChefHat className="h-3.5 w-3.5 text-accent" />
          {t('quickAssist.cookingWorkbenchShort')}
        </button>
        <button
          type="button"
          onClick={() => setPlanetRouteOpen(true)}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg-secondary px-2.5 py-1 text-xs font-medium text-text-primary transition-colors hover:border-accent/40 hover:bg-accent/10 hover:text-accent"
          title={t('quickAssist.planetRouteWorkbenchTooltip')}
        >
          <MapIcon className="h-3.5 w-3.5 text-accent" />
          {t('quickAssist.planetRouteWorkbenchShort')}
        </button>
        {isTauri() && (
          <>
            <button
              type="button"
              onClick={() => handleToggleMaster(!assistEnabled)}
              className={clsx(
                'inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors',
                assistEnabled
                  ? assistStatus === 'error'
                    ? 'border-warning/50 bg-warning/15 text-warning hover:bg-warning/25'
                    : 'border-accent/50 bg-accent/15 text-accent hover:bg-accent/25'
                  : 'border-border bg-bg-secondary text-text-primary hover:bg-bg-hover',
              )}
              title={
                assistError ||
                (selectedCount > 0
                  ? t('residentAssist.compactTooltipSelected', {
                      status: getExplorationStatusLabel(assistStatus),
                      hotkey: dialogueHotkey,
                      items: enabledItems
                        .map((i) => t(`residentAssist.features.${i.key}.label`))
                        .join(t('residentAssist.itemSeparator')),
                    })
                  : t('residentAssist.compactTooltipEmpty', { hotkey: dialogueHotkey }))
              }
            >
              <Sparkles className="h-3.5 w-3.5" />
              {assistEnabled
                ? t('residentAssist.compactOn', { count: selectedCount })
                : selectedCount > 0
                  ? t('residentAssist.compactWithCount', { count: selectedCount })
                  : t('residentAssist.title')}
            </button>
            <button
              type="button"
              onClick={() => setAssistModalOpen(true)}
              className={clsx(
                'inline-flex items-center gap-1 rounded-md border px-2 py-1 text-xs font-medium transition-colors',
                assistModalOpen
                  ? 'border-accent/50 bg-accent/15 text-accent'
                  : 'border-border bg-bg-secondary text-text-secondary hover:bg-bg-hover hover:text-text-primary',
              )}
              title={t('residentAssist.configTooltip')}
              aria-expanded={assistModalOpen}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
            </button>
          </>
        )}
        <ResidentAssistModal
          open={assistModalOpen}
          onClose={() => setAssistModalOpen(false)}
          hotkeyLabel={dialogueHotkey}
        />
        <FlowerWorkbenchModal
          open={flowerOpen}
          onClose={() => setFlowerOpen(false)}
          initialTarget={flowerJumpTarget}
        />
        <CropWorkbenchModal
          open={cropOpen}
          onClose={() => setCropOpen(false)}
          initialTab={cropInitialTab}
          onJumpToFlower={handleJumpToFlower}
        />
        <CookingWorkbenchModal open={cookingOpen} onClose={() => setCookingOpen(false)} />
        <PlanetRouteWorkbenchModal open={planetRouteOpen} onClose={() => setPlanetRouteOpen(false)} />
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-border bg-bg-secondary p-3.5 space-y-2.5">
      {/* 标题行 */}
      <div className="flex items-center justify-between gap-2">
        <span className="truncate text-[13px] font-semibold tracking-tight text-text-primary">
          {t('quickAssist.title')}
        </span>
        <span className="shrink-0 rounded-md bg-accent/12 px-2 py-0.5 text-[11px] font-medium text-accent tabular-nums">
          {dayKey}
        </span>
      </div>

      {/* 顶部双状态条：日切倒计时 + 格连菜市 */}
      <div className="grid grid-cols-2 gap-2">
        <div
          className="flex flex-col justify-between gap-1 rounded-xl border border-border/70 bg-bg-primary/70 px-2.5 py-2"
          title={t('quickAssist.resetTooltip', { dayKey, countdown: resetCountdown })}
        >
          <span className="inline-flex items-center gap-1.5 min-w-0 text-xs font-medium text-text-secondary">
            <Clock className="h-3.5 w-3.5 shrink-0 text-accent" />
            <span className="truncate">{t('quickAssist.resetTileLabel')}</span>
          </span>
          <span className="truncate text-[13px] font-semibold text-text-primary tabular-nums leading-tight">
            {resetCountdown}
          </span>
        </div>

        <button
          type="button"
          onClick={() => openCropWorkbench('market')}
          className="flex flex-col justify-between gap-1 rounded-xl border border-border/70 bg-bg-primary/70 px-2.5 py-2 text-left transition-colors hover:border-accent/45 hover:bg-accent/10 group"
          title={`${t('quickAssist.marketNextCountdown', {
            next: market.nextLabel,
            countdown: market.countdown,
          })} · ${t('quickAssist.cropMarketOpenTooltip')}`}
        >
          <span className="flex w-full items-center justify-between gap-1 min-w-0">
            <span className="inline-flex items-center gap-1 min-w-0 text-xs">
              <Store className="h-3.5 w-3.5 shrink-0 text-sky-600 dark:text-sky-300" />
              <span className="truncate font-medium text-text-primary/90 group-hover:text-accent transition-colors">
                {t('quickAssist.marketTitle')}
              </span>
            </span>
            <span className="shrink-0 rounded bg-sky-500/18 px-1.5 py-0.5 text-[11px] font-semibold leading-none text-sky-700 dark:text-sky-300">
              {market.label}
            </span>
          </span>
          <span className="flex w-full items-center justify-between gap-1 min-w-0 leading-tight">
            <span className="truncate text-[13px] font-semibold text-text-primary tabular-nums">
              {market.countdown}
            </span>
            <span className="inline-flex shrink-0 items-center gap-0.5 text-[11.5px] font-medium text-text-secondary tabular-nums group-hover:text-accent transition-colors">
              <span>{marketNextClock}</span>
              <ChevronRight className="h-3.5 w-3.5" />
            </span>
          </span>
        </button>
      </div>

      {/* 常用工作台：2×2 磁贴布局 */}
      <div className="grid grid-cols-2 gap-2">
        <button
          type="button"
          onClick={() => {
            setFlowerJumpTarget(null);
            setFlowerOpen(true);
          }}
          className="flex flex-col items-center gap-1.5 rounded-xl border border-border/70 bg-bg-primary/70 px-2 py-2.5 text-center transition-colors hover:border-accent/45 hover:bg-accent/10 group"
          title={t('quickAssist.flowerWorkbenchTooltip')}
        >
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-pink-500/16 text-pink-600 dark:text-pink-300 transition-transform group-hover:scale-105">
            <Flower2 className="h-4 w-4" />
          </span>
          <span className="max-w-full truncate text-[12.5px] font-semibold leading-tight text-text-primary group-hover:text-accent transition-colors">
            {t('quickAssist.flowerTileTitle')}
          </span>
          <span className="max-w-full truncate text-[11.5px] leading-tight text-text-secondary">
            {t('quickAssist.flowerTileSub')}
          </span>
        </button>

        <button
          type="button"
          onClick={() => openCropWorkbench('radiant')}
          className="flex flex-col items-center gap-1.5 rounded-xl border border-border/70 bg-bg-primary/70 px-2 py-2.5 text-center transition-colors hover:border-accent/45 hover:bg-accent/10 group"
          title={t('quickAssist.cropWorkbenchTooltip')}
        >
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/16 text-emerald-700 dark:text-emerald-300 transition-transform group-hover:scale-105">
            <Sprout className="h-4 w-4" />
          </span>
          <span className="max-w-full truncate text-[12.5px] font-semibold leading-tight text-text-primary group-hover:text-accent transition-colors">
            {t('quickAssist.cropTileTitle')}
          </span>
          <span className="max-w-full truncate text-[11.5px] leading-tight text-text-secondary">
            {t('quickAssist.cropTileSub')}
          </span>
        </button>

        <button
          type="button"
          onClick={() => setCookingOpen(true)}
          className="flex flex-col items-center gap-1.5 rounded-xl border border-border/70 bg-bg-primary/70 px-2 py-2.5 text-center transition-colors hover:border-accent/45 hover:bg-accent/10 group"
          title={t('quickAssist.cookingWorkbenchTooltip')}
        >
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-amber-500/16 text-amber-700 dark:text-amber-300 transition-transform group-hover:scale-105">
            <ChefHat className="h-4 w-4" />
          </span>
          <span className="max-w-full truncate text-[12.5px] font-semibold leading-tight text-text-primary group-hover:text-accent transition-colors">
            {t('quickAssist.cookingTileTitle')}
          </span>
          <span className="max-w-full truncate text-[11.5px] leading-tight text-text-secondary">
            {t('quickAssist.cookingTileSub')}
          </span>
        </button>

        <button
          type="button"
          onClick={() => setPlanetRouteOpen(true)}
          className="flex flex-col items-center gap-1.5 rounded-xl border border-border/70 bg-bg-primary/70 px-2 py-2.5 text-center transition-colors hover:border-accent/45 hover:bg-accent/10 group"
          title={t('quickAssist.planetRouteWorkbenchTooltip')}
        >
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-500/16 text-sky-600 dark:text-sky-300 transition-transform group-hover:scale-105">
            <MapIcon className="h-4 w-4" />
          </span>
          <span className="max-w-full truncate text-[12.5px] font-semibold leading-tight text-text-primary group-hover:text-accent transition-colors">
            {t('quickAssist.planetRouteTileTitle')}
          </span>
          <span className="max-w-full truncate text-[11.5px] leading-tight text-text-secondary">
            {t('quickAssist.planetRouteTileSub')}
          </span>
        </button>
      </div>

      {/* 常驻辅助：上下通栏结构 */}
      {isTauri() && (
        <div
          className={clsx(
            'overflow-hidden rounded-xl border transition-colors',
            assistEnabled
              ? assistStatus === 'error'
                ? 'border-warning/50 bg-warning/10'
                : 'border-accent/40 bg-accent/8'
              : 'border-border/70 bg-bg-primary/70',
          )}
        >
          {/* 统一总开关行 */}
          <label
            className="relative flex cursor-pointer items-center justify-between gap-2 px-3 py-2.5"
            title={assistError || t('residentAssist.masterTooltip')}
          >
            <div className="flex min-w-0 items-center gap-2.5">
              <span
                className={clsx(
                  'flex h-8 w-8 shrink-0 items-center justify-center rounded-lg transition-colors',
                  assistEnabled
                    ? assistStatus === 'error'
                      ? 'bg-warning/18 text-warning'
                      : 'bg-accent/18 text-accent'
                    : 'bg-bg-tertiary text-text-secondary',
                )}
              >
                <Sparkles className="h-4 w-4" />
              </span>
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[13px] font-semibold text-text-primary">
                    {t('residentAssist.title')}
                  </span>
                  <span className="rounded border border-border/70 bg-bg-tertiary px-1.5 py-0.5 font-mono text-[11px] font-medium leading-none text-text-primary/90">
                    {dialogueHotkey}
                  </span>
                  {assistEnabled && (
                    <span
                      className={clsx(
                        'inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-semibold leading-none',
                        assistStatus === 'running'
                          ? 'bg-accent/18 text-accent'
                          : assistStatus === 'error'
                            ? 'bg-warning/18 text-warning'
                            : 'bg-bg-secondary text-text-secondary',
                      )}
                    >
                      <span
                        className={clsx(
                          'h-1.5 w-1.5 rounded-full',
                          assistStatus === 'running'
                            ? 'bg-accent animate-pulse'
                            : assistStatus === 'error'
                              ? 'bg-warning'
                              : 'bg-text-secondary',
                        )}
                      />
                      {getExplorationStatusLabel(assistStatus)}
                    </span>
                  )}
                </div>
                <p className="mt-0.5 truncate text-xs text-text-secondary">
                  {assistError ||
                    (selectedCount > 0
                      ? t('residentAssist.selectedCountShort', {
                          selected: selectedCount,
                          total: totalCount,
                        })
                      : t('residentAssist.noneSelectedHint'))}
                </p>
              </div>
            </div>
            <input
              type="checkbox"
              role="switch"
              className="peer sr-only"
              checked={assistEnabled}
              onChange={(event) => handleToggleMaster(event.target.checked)}
            />
            <SwitchTrack checked={assistEnabled} />
          </label>

          {/* 全宽已选功能标签 + 底部通栏管理入口 */}
          <button
            type="button"
            onClick={() => setAssistModalOpen(true)}
            className="block w-full border-t border-border/60 text-left transition-colors hover:bg-bg-hover/45 group"
            aria-haspopup="dialog"
            aria-expanded={assistModalOpen}
          >
            <div className="flex flex-wrap items-center gap-1.5 px-3 py-2">
              {selectedCount > 0 ? (
                enabledItems.map((item) => (
                  <span
                    key={item.key}
                    className={clsx(
                      'inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium',
                      assistEnabled
                        ? 'border-accent/30 bg-accent/16 text-accent'
                        : 'border-border/65 bg-bg-tertiary text-text-primary/90',
                    )}
                  >
                    {t(`residentAssist.features.${item.key}.shortLabel`)}
                  </span>
                ))
              ) : (
                <span className="text-xs text-text-secondary">
                  {t('residentAssist.clickToConfigure')}
                </span>
              )}
            </div>
            <div className="flex items-center justify-between border-t border-border/50 bg-bg-secondary/45 px-3 py-1.5 text-xs font-medium text-text-primary/90 transition-colors group-hover:text-accent">
              <span className="inline-flex items-center gap-1.5">
                <SlidersHorizontal className="h-3.5 w-3.5 text-text-secondary group-hover:text-accent transition-colors" />
                <span>{t('residentAssist.manageSwitches')}</span>
              </span>
              <span className="inline-flex items-center gap-1 text-xs font-medium tabular-nums text-text-secondary group-hover:text-accent transition-colors">
                <span>
                  {selectedCount}/{totalCount}
                </span>
                <ChevronRight className="h-3.5 w-3.5" />
              </span>
            </div>
          </button>
        </div>
      )}

      <ResidentAssistModal
        open={assistModalOpen}
        onClose={() => setAssistModalOpen(false)}
        hotkeyLabel={dialogueHotkey}
      />
      <FlowerWorkbenchModal
        open={flowerOpen}
        onClose={() => setFlowerOpen(false)}
        initialTarget={flowerJumpTarget}
      />
      <CropWorkbenchModal
        open={cropOpen}
        onClose={() => setCropOpen(false)}
        initialTab={cropInitialTab}
        onJumpToFlower={handleJumpToFlower}
      />
      <CookingWorkbenchModal open={cookingOpen} onClose={() => setCookingOpen(false)} />
      <PlanetRouteWorkbenchModal open={planetRouteOpen} onClose={() => setPlanetRouteOpen(false)} />
    </div>
  );
}
