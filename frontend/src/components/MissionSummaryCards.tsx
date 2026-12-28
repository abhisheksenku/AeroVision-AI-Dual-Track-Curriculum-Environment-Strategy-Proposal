import type { FC } from 'react';
import { ShieldCheck, ShieldAlert, Car, Clock, Zap } from 'lucide-react';
import type { MissionAnalytics } from '../types';

interface MissionSummaryCardsProps {
  analytics: MissionAnalytics | null;
}

export const MissionSummaryCards: FC<MissionSummaryCardsProps> = ({ analytics }) => {
  if (!analytics) {
    return (
      <div className="grid grid-cols-2 gap-3">
        {[1, 2, 3, 4].map((i) => (
          <div key={i} className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 animate-pulse h-28" />
        ))}
      </div>
    );
  }

  const isCompliant = analytics.safety_audit.compliance_status === 'COMPLIANT';

  // Calculate highest recorded speed in mission
  let maxFleetSpeed = 0;
  if (analytics.class_statistics) {
    Object.values(analytics.class_statistics).forEach((stat) => {
      if (stat.max_speed_kmh > maxFleetSpeed) {
        maxFleetSpeed = stat.max_speed_kmh;
      }
    });
  }

  return (
    <div className="grid grid-cols-2 gap-3">
      {/* 1. Tracked Objects */}
      <div className="p-3.5 rounded-xl bg-slate-900/90 border border-slate-800/90 hover:border-sky-500/30 transition shadow-sm flex flex-col justify-between">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-medium text-slate-400">Total Objects</span>
          <div className="p-2 rounded-lg bg-sky-500/10 border border-sky-500/20 text-sky-400">
            <Car className="w-4 h-4" />
          </div>
        </div>
        <div className="mt-2">
          <span className="text-2xl font-black text-slate-100 tracking-tight">
            {analytics.total_unique_objects}
          </span>
          <p className="text-[10px] text-sky-400 font-mono mt-0.5">
            {Object.keys(analytics.counts_by_class || {}).length} unique classes
          </p>
        </div>
      </div>

      {/* 2. Mission Duration */}
      <div className="p-3.5 rounded-xl bg-slate-900/90 border border-slate-800/90 hover:border-indigo-500/30 transition shadow-sm flex flex-col justify-between">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-medium text-slate-400">Duration</span>
          <div className="p-2 rounded-lg bg-indigo-500/10 border border-indigo-500/20 text-indigo-400">
            <Clock className="w-4 h-4" />
          </div>
        </div>
        <div className="mt-2">
          <span className="text-2xl font-black text-slate-100 tracking-tight">
            {analytics.duration_sec.toFixed(1)}s
          </span>
          <p className="text-[10px] text-indigo-400 font-mono mt-0.5">
            GSD 0.05m calibrated
          </p>
        </div>
      </div>

      {/* 3. Peak Velocity */}
      <div className="p-3.5 rounded-xl bg-slate-900/90 border border-slate-800/90 hover:border-amber-500/30 transition shadow-sm flex flex-col justify-between">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-medium text-slate-400">Peak Velocity</span>
          <div className="p-2 rounded-lg bg-amber-500/10 border border-amber-500/20 text-amber-400">
            <Zap className="w-4 h-4" />
          </div>
        </div>
        <div className="mt-2">
          <div className="flex items-baseline space-x-1">
            <span className="text-2xl font-black text-slate-100 tracking-tight">
              {maxFleetSpeed.toFixed(1)}
            </span>
            <span className="text-xs font-semibold text-slate-400">km/h</span>
          </div>
          <p className="text-[10px] text-amber-400 font-mono mt-0.5">
            EMA smoothed
          </p>
        </div>
      </div>

      {/* 4. Compliance & Safety Audit */}
      <div
        className={`p-3.5 rounded-xl border flex flex-col justify-between transition shadow-sm ${
          isCompliant
            ? 'bg-emerald-950/20 border-emerald-500/30 hover:border-emerald-500/50'
            : 'bg-rose-950/20 border-rose-500/30 hover:border-rose-500/50'
        }`}
      >
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-medium text-slate-400">Safety Audit</span>
          <div
            className={`p-2 rounded-lg border ${
              isCompliant
                ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400'
                : 'bg-rose-500/10 border-rose-500/30 text-rose-400'
            }`}
          >
            {isCompliant ? <ShieldCheck className="w-4 h-4" /> : <ShieldAlert className="w-4 h-4" />}
          </div>
        </div>
        <div className="mt-2">
          <span
            className={`text-xl font-black tracking-tight ${
              isCompliant ? 'text-emerald-400' : 'text-rose-400'
            }`}
          >
            {isCompliant ? 'COMPLIANT' : 'FLAGGED'}
          </span>
          <p className={`text-[10px] font-mono mt-0.5 ${isCompliant ? 'text-emerald-400' : 'text-rose-400'}`}>
            {analytics.safety_audit.total_violations} safety incident
            {analytics.safety_audit.total_violations === 1 ? '' : 's'}
          </p>
        </div>
      </div>
    </div>
  );
};
