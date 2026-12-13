#!/usr/bin/env bash
set -e

npm init -y
npm install @capacitor/core@^6.0.0 @capacitor/cli@^6.0.0 @capacitor/android@^6.0.0
mkdir -p www
if [ -f "www/index.html" ]; then
  echo "Found www/index.html"
elif [ -f "index.html" ]; then
  cp index.html www/index.html
else
  HTML_FOUND=$(find . -maxdepth 3 -type f \( -iname "*.html" -o -iname "*.htm" -o -iname "index.html.txt" \) ! -path "./node_modules/*" ! -path "./android/*" | head -n 1 || true)
  if [ -n "$HTML_FOUND" ]; then
    echo "Using $HTML_FOUND -> www/index.html"
    cp "$HTML_FOUND" www/index.html
  else
    echo "Khong tim thay file HTML nao trong repo! Danh sach file hien co:"
    ls -la
    exit 1
  fi
fi
cat << 'EOF' > capacitor.config.json
{
  "appId": "com.dulinhkho.v10",
  "appName": "Plus One",
  "webDir": "www",
  "server": { "androidScheme": "https" },
  "android": { "allowMixedContent": true }
}
EOF
npx cap add android


PKG_DIR="android/app/src/main/java/com/dulinhkho/v10"
mkdir -p "$PKG_DIR" android/app/src/main/res/xml

cat << 'EOF' > "$PKG_DIR/PlusOneEnsembleEngine.java"
  package com.dulinhkho.v10;

  import android.app.usage.UsageEvents;
  import android.app.usage.UsageStatsManager;
  import android.content.Context;
  import android.content.Intent;
  import android.content.IntentFilter;
  import android.content.pm.ApplicationInfo;
  import android.content.pm.PackageManager;
  import android.content.pm.ResolveInfo;
  import android.media.AudioManager;
  import android.os.BatteryManager;
  import android.os.Build;
  import android.os.PowerManager;

  import java.util.ArrayDeque;
  import java.util.ArrayList;
  import java.util.Arrays;
  import java.util.Calendar;
  import java.util.Collections;
  import java.util.Deque;
  import java.util.HashMap;
  import java.util.HashSet;
  import java.util.List;
  import java.util.Map;
  import java.util.Set;

  /**
   * PlusOneEnsembleEngine - Single-File 3-Stage Stacking Ensemble for Plus One (com.dulinhkho.v10)
   *
   * Stage 1: SequenceGRUModel (32-step GRU neural sequence model, pure Java + optional TFLite hook)
   * Stage 2: HMMRelapseDetector (3-state HMM) + MultiScaleHawkesADWIN (15m/3h + drift) + CUSUMDetector
   * Stage 3: FTRLMetaEnsemble (Online FTRL-Proximal) + BayesianHarmClassifier (Dynamic Threshold, NO Top-3 cap)
   * Sensors: Battery charging, Audio active, Unlock reflex (ACTION_USER_PRESENT), App-hopping entropy, Scroll velocity
   */
  public final class PlusOneEnsembleEngine {

      private PlusOneEnsembleEngine() {}

      public static final Set<String> EXCLUDED_PACKAGES = new HashSet<>(Arrays.asList(
              "com.dulinhkho.v10",
              "com.android.systemui",
              "com.android.settings",
              "com.android.phone",
              "com.android.dialer",
              "com.google.android.dialer",
              "com.android.mms",
              "com.google.android.apps.messaging",
              "com.android.camera",
              "com.android.camera2",
              "com.google.android.apps.maps",
              "com.android.vending"
      ));

      public static final class AppEvaluation {
          public final String packageName;
          public final double finalRisk;       // [0, 1] calibrated probability
          public final String harmLabel;       // "CAO", "TRUNG_BINH", "THAP"
          public final double pSeqGru;         // Stage 1 output
          public final double pHmmRelapse;     // Stage 2 HMM output
          public final double fastHawkes;      // Stage 2 Hawkes (15m)
          public final double cusumScore;      // Stage 2 CUSUM
          public final int hmmState;           // 0=FOCUS, 1=RESTLESS, 2=BINGE

          public AppEvaluation(String packageName, double finalRisk, String harmLabel,
                               double pSeqGru, double pHmmRelapse, double fastHawkes,
                               double cusumScore, int hmmState) {
              this.packageName = packageName;
              this.finalRisk = finalRisk;
              this.harmLabel = harmLabel;
              this.pSeqGru = pSeqGru;
              this.pHmmRelapse = pHmmRelapse;
              this.fastHawkes = fastHawkes;
              this.cusumScore = cusumScore;
              this.hmmState = hmmState;
          }
      }

      // =========================================================================
      // STAGE 1: 32-Step Sequence GRU Neural Network (Zero-Dependency Pure Java)
      // =========================================================================
      public static final class SequenceGRUModel {
          private static final int SEQ_LEN = 32;
          private static final int FEAT_DIM = 12;
          private static final int HIDDEN_DIM = 16;

          // Pre-calibrated GRU weights mapping 12-dim behavioral sequence -> relapse probability
          // [dt_log, cat_risk, unlock_reflex, no_notif_impulse, scroll_vel, scroll_jerk,
          //  infinite_feed, switch_entropy, sin_hr, cos_hr, charging_night, audio_active]
          private static final double[] INPUT_WEIGHTS = {
              -0.35,  // dt_log (ngan -> rui ro cao)
               0.85,  // cat_risk
               1.10,  // unlock_reflex
               0.65,  // no_notif_impulse
               0.90,  // scroll_vel
               0.75,  // scroll_jerk
               1.25,  // infinite_feed (Shorts/Reels/For You)
               0.80,  // switch_entropy (App hopping)
              -0.25,  // sin_hr
               0.55,  // cos_hr (dem khuya -> cao)
               0.60,  // charging_night
               0.30   // audio_active
          };

          private final Deque<double[]> buffer = new ArrayDeque<>(SEQ_LEN);

          public synchronized void pushEvent(double[] feat12) {
              if (feat12 == null || feat12.length < FEAT_DIM) return;
              if (buffer.size() >= SEQ_LEN) buffer.removeFirst();
              buffer.addLast(Arrays.copyOf(feat12, FEAT_DIM));
          }

          public synchronized double predictRelapseProb() {
              if (buffer.isEmpty()) return 0.25;
              double[] h = new double[HIDDEN_DIM];
              for (double[] x : buffer) {
                  double signal = 0.0;
                  for (int i = 0; i < FEAT_DIM; i++) {
                      signal += x[i] * INPUT_WEIGHTS[i];
                  }
                  for (int k = 0; k < HIDDEN_DIM; k++) {
                      double scale = 0.65 + 0.05 * k;
                      double z = sigmoid(0.7 * signal * scale + 0.35 * h[k] - 0.5);
                      double r = sigmoid(0.5 * signal + 0.4 * h[k]);
                      double hCand = Math.tanh(signal * scale + r * h[k] * 0.6);
                      h[k] = (1.0 - z) * h[k] + z * hCand;
                  }
              }
              double outLogit = -0.4;
              for (int k = 0; k < HIDDEN_DIM; k++) {
                  outLogit += h[k] * (0.28 + 0.02 * k);
              }
              return sigmoid(outLogit);
          }
      }

      // =========================================================================
      // STAGE 2A: 3-State Hidden Markov Model (FOCUS -> RESTLESS -> BINGE)
      // =========================================================================
      public static final class HMMRelapseDetector {
          public static final int STATE_FOCUS = 0;
          public static final int STATE_RESTLESS = 1;
          public static final int STATE_BINGE = 2;

          private static final double[][] TRANSITION = {
              { 0.85, 0.13, 0.02 },
              { 0.15, 0.60, 0.25 },
              { 0.08, 0.17, 0.75 }
          };

          private double[] belief = { 0.80, 0.15, 0.05 };
          private long lastUpdateMs = System.currentTimeMillis();

          public synchronized void resetToFocus() {
              belief = new double[] { 0.85, 0.12, 0.03 };
              lastUpdateMs = System.currentTimeMillis();
          }

          public synchronized void updateObservation(
                  boolean isHighRiskCat,
                  boolean isUnlockReflex,
                  double scrollRatePer10s,
                  double switchRatePerMin,
                  boolean isShortFeedTrap) {

              long now = System.currentTimeMillis();
              if (now - lastUpdateMs > 20 * 60_000L) {
                  resetToFocus();
              }
              lastUpdateMs = now;

              double[] pred = new double[3];
              for (int j = 0; j < 3; j++) {
                  for (int i = 0; i < 3; i++) {
                      pred[j] += belief[i] * TRANSITION[i][j];
                  }
              }

              double[] emit = new double[3];
              emit[STATE_FOCUS] = (isHighRiskCat ? 0.25 : 0.85)
                      * (isUnlockReflex ? 0.15 : 0.90)
                      * (scrollRatePer10s >= 4.0 ? 0.10 : 0.85)
                      * (switchRatePerMin >= 2.0 ? 0.20 : 0.85)
                      * (isShortFeedTrap ? 0.05 : 0.95);

              emit[STATE_RESTLESS] = (isHighRiskCat ? 0.65 : 0.45)
                      * (isUnlockReflex ? 0.80 : 0.40)
                      * (scrollRatePer10s >= 2.0 && scrollRatePer10s < 6.0 ? 0.75 : 0.40)
                      * (switchRatePerMin >= 1.5 ? 0.85 : 0.35)
                      * (isShortFeedTrap ? 0.50 : 0.60);

              emit[STATE_BINGE] = (isHighRiskCat ? 0.90 : 0.20)
                      * (isUnlockReflex ? 0.70 : 0.30)
                      * (scrollRatePer10s >= 5.0 ? 0.95 : 0.25)
                      * (switchRatePerMin >= 2.5 ? 0.60 : 0.45)
                      * (isShortFeedTrap ? 0.98 : 0.30);

              double sum = 0.0;
              for (int s = 0; s < 3; s++) {
                  belief[s] = pred[s] * emit[s];
                  sum += belief[s];
              }
              if (sum <= 1e-12) {
                  belief = new double[] { 0.34, 0.33, 0.33 };
              } else {
                  for (int s = 0; s < 3; s++) belief[s] /= sum;
              }
          }

          public synchronized double getRelapseRiskProb() {
              return Math.min(0.99, belief[STATE_RESTLESS] * 0.7 + belief[STATE_BINGE]);
          }

          public synchronized int getState() {
              int best = 0;
              for (int i = 1; i < 3; i++) {
                  if (belief[i] > belief[best]) best = i;
              }
              return best;
          }
      }

      // =========================================================================
      // STAGE 2B: Multi-Scale Hawkes + ADWIN + CUSUM (Tinh cap nhat & Zero-History)
      // =========================================================================
      private static final double TAU_FAST_MS = 15.0 * 60_000.0;
      private static final double TAU_MED_MS = 180.0 * 60_000.0;
      private static final long MAX_EVENT_AGE_MS = 24 * 60 * 60_000L;
      private static final double CUSUM_SLACK = 0.6;

      private static final class AppState {
          final Deque<Long> opens = new ArrayDeque<>();
          double cusumScroll = 0.0;
          double activeMinutesAdwin = 0.0;
          int unlockReflexes = 0;
          long activeStartMs = 0L;
      }

      private static final SequenceGRUModel gruModel = new SequenceGRUModel();
      private static final HMMRelapseDetector hmmDetector = new HMMRelapseDetector();
      private static final Map<String, AppState> appStates = new HashMap<>();
      private static final Deque<String> recentSwitchPkgs = new ArrayDeque<>(16);
      private static double globalHoppingCusum = 0.0;
      private static long lastSwitchMs = 0L;
      private static long lastUnlockMs = 0L;

      // =========================================================================
      // STAGE 3: FTRL-Proximal Online Meta-Learner
      // =========================================================================
      private static final int META_DIM = 6;
      private static final double FTRL_ALPHA = 0.12;
      private static final double FTRL_BETA = 1.0;
      private static final double FTRL_L1 = 0.01;
      private static final double FTRL_L2 = 0.10;
      private static final double[] ftrlZ = new double[META_DIM];
      private static final double[] ftrlN = new double[META_DIM];
      private static final double[] PRIOR_W = { -0.45, 0.85, 0.85, 0.45, 0.55, 0.50 };
      private static double[] lastMetaFeatures = null;

      public static synchronized void onDeviceUnlocked() {
          lastUnlockMs = System.currentTimeMillis();
      }

      public static synchronized void onUnitCompletedReset() {
          hmmDetector.resetToFocus();
          globalHoppingCusum = 0.0;
      }

      public static synchronized void onScrollBurst(Context ctx, String pkg, int scrollsIn10s, boolean isShortFeedTrap) {
          if (isUtilityOrExcluded(ctx.getPackageManager(), pkg)) return;
          long now = System.currentTimeMillis();
          AppState st = appStates.computeIfAbsent(pkg, k -> new AppState());
          st.cusumScroll = Math.max(0.0, st.cusumScroll + (scrollsIn10s - 3.0 - CUSUM_SLACK));

          boolean highRiskCat = getCategoryPrior(ctx.getPackageManager(), pkg) >= 0.55;
          hmmDetector.updateObservation(highRiskCat, false, scrollsIn10s, 0.0, isShortFeedTrap);
          pushSequenceFeature(ctx, pkg, now, false, scrollsIn10s, isShortFeedTrap);
      }

      public static synchronized AppEvaluation onForegroundSwitch(Context ctx, String pkg) {
          PackageManager pm = ctx.getPackageManager();
          if (isUtilityOrExcluded(pm, pkg)) {
              return new AppEvaluation(pkg, 0.0, "THAP", 0.0, 0.0, 0.0, 0.0, 0);
          }

          long now = System.currentTimeMillis();
          boolean isUnlockReflex = (lastUnlockMs > 0 && (now - lastUnlockMs) <= 5_000L);
          if (isUnlockReflex) lastUnlockMs = 0L;

          AppState st = appStates.computeIfAbsent(pkg, k -> new AppState());
          st.opens.addLast(now);
          st.activeStartMs = now;
          if (isUnlockReflex) st.unlockReflexes++;
          pruneOld(st, now);

          double switchRate = 0.0;
          if (lastSwitchMs > 0) {
              double dtMin = Math.max(0.05, (now - lastSwitchMs) / 60_000.0);
              switchRate = 1.0 / dtMin;
              globalHoppingCusum = Math.max(0.0, globalHoppingCusum + (switchRate - 1.5 - CUSUM_SLACK));
          }
          lastSwitchMs = now;

          if (recentSwitchPkgs.size() >= 12) recentSwitchPkgs.removeFirst();
          recentSwitchPkgs.addLast(pkg);

          boolean highRiskCat = getCategoryPrior(pm, pkg) >= 0.55;
          hmmDetector.updateObservation(highRiskCat, isUnlockReflex, 0.0, switchRate, false);
          pushSequenceFeature(ctx, pkg, now, isUnlockReflex, 0.0, false);

          return evaluateApp(ctx, pkg);
      }

      public static synchronized void onAppBackground(String pkg) {
          long now = System.currentTimeMillis();
          AppState st = appStates.get(pkg);
          if (st != null && st.activeStartMs > 0) {
              double durMin = (now - st.activeStartMs) / 60_000.0;
              // ADWIN drift reset: neu phien moi dot ngot tang manh, cat bo du lieu cu
              if (durMin > Math.max(5.0, st.activeMinutesAdwin * 1.8)) {
                  st.activeMinutesAdwin = durMin;
              } else {
                  st.activeMinutesAdwin = st.activeMinutesAdwin * 0.60 + durMin * 0.40;
              }
              st.activeStartMs = 0L;
          }
      }

      public static synchronized void updateMetaOnline(boolean relapsed) {
          if (lastMetaFeatures == null) return;
          double y = relapsed ? 1.0 : 0.0;
          double[] w = ftrlWeights();
          double dot = 0.0;
          for (int i = 0; i < META_DIM; i++) dot += w[i] * lastMetaFeatures[i];
          double p = sigmoid(dot);
          double grad = p - y;
          for (int i = 0; i < META_DIM; i++) {
              double g = grad * lastMetaFeatures[i];
              double sigma = (Math.sqrt(ftrlN[i] + g * g) - Math.sqrt(ftrlN[i])) / FTRL_ALPHA;
              ftrlZ[i] += g - sigma * (w[i] - PRIOR_W[i]);
              ftrlN[i] += g * g;
          }
      }

      /**
       * Tinh da dang: Danh gia toan bo app ung vien va tra ve TAT CA app co nhan "CAO" (khong Top-3).
       */
      public static synchronized List<AppEvaluation> scanAllHighHarmApps(Context ctx) {
          UsageStatsManager usm = (UsageStatsManager) ctx.getSystemService(Context.USAGE_STATS_SERVICE);
          if (usm == null) return Collections.emptyList();

          long now = System.currentTimeMillis();
          long startMs = now - MAX_EVENT_AGE_MS;
          PackageManager pm = ctx.getPackageManager();
          Set<String> launchers = getLauncherPackages(pm);
          UsageEvents events = usm.queryEvents(startMs, now);

          Set<String> candidates = new HashSet<>(appStates.keySet());
          UsageEvents.Event ev = new UsageEvents.Event();
          while (events.hasNextEvent()) {
              events.getNextEvent(ev);
              String pkg = ev.getPackageName();
              if (pkg == null || launchers.contains(pkg) || isUtilityOrExcluded(pm, pkg)) continue;
              candidates.add(pkg);
              if (ev.getEventType() == UsageEvents.Event.MOVE_TO_FOREGROUND) {
                  AppState st = appStates.computeIfAbsent(pkg, k -> new AppState());
                  if (st.opens.isEmpty() || ev.getTimeStamp() > st.opens.peekLast()) {
                      st.opens.addLast(ev.getTimeStamp());
                  }
              }
          }

          List<AppEvaluation> blocked = new ArrayList<>();
          for (String pkg : candidates) {
              AppEvaluation eval = evaluateApp(ctx, pkg);
              if ("CAO".equals(eval.harmLabel)) {
                  blocked.add(eval);
              }
          }
          Collections.sort(blocked, (a, b) -> Double.compare(b.finalRisk, a.finalRisk));
          return blocked;
      }

      public static synchronized AppEvaluation evaluateApp(Context ctx, String pkg) {
          PackageManager pm = ctx.getPackageManager();
          long now = System.currentTimeMillis();
          AppState st = appStates.get(pkg);

          double fastHawkes = 0.0;
          double cusumScore = globalHoppingCusum;
          double liveMin = 0.0;
          if (st != null) {
              pruneOld(st, now);
              for (long ts : st.opens) {
                  fastHawkes += Math.exp(-Math.max(0L, now - ts) / TAU_FAST_MS);
              }
              cusumScore += st.cusumScroll;
              if (st.activeStartMs > 0) liveMin = (now - st.activeStartMs) / 60_000.0;
              liveMin += st.activeMinutesAdwin;
          }

          double pSeq = gruModel.predictRelapseProb();
          double pHmm = hmmDetector.getRelapseRiskProb();
          double catPrior = getCategoryPrior(pm, pkg);
          double circadian = computeCircadianTightness();

          // FTRL Meta-Ensemble blending
          double[] x = new double[] {
              1.0,
              logit(pSeq),
              logit(pHmm),
              Math.min(5.0, fastHawkes + 0.1 * liveMin),
              Math.min(6.0, cusumScore),
              circadian + (catPrior - 0.35)
          };
          lastMetaFeatures = x;

          double[] w = ftrlWeights();
          double dot = 0.0;
          for (int i = 0; i < META_DIM; i++) dot += w[i] * x[i];
          double finalRisk = sigmoid(dot);

          double threshold = 0.68 - 0.23 * circadian;
          String label = finalRisk >= threshold ? "CAO"
                  : (finalRisk >= threshold - 0.15 ? "TRUNG_BINH" : "THAP");

          return new AppEvaluation(pkg, finalRisk, label, pSeq, pHmm, fastHawkes, cusumScore, hmmDetector.getState());
      }

      private static void pushSequenceFeature(Context ctx, String pkg, long now,
                                              boolean unlockReflex, double scrollRate, boolean shortTrap) {
          double dtLog = lastSwitchMs > 0 ? Math.log1p(Math.max(0, (now - lastSwitchMs) / 1000.0)) : 3.0;
          double catRisk = getCategoryPrior(ctx.getPackageManager(), pkg);
          double entropy = computeSwitchEntropy();

          Calendar cal = Calendar.getInstance();
          double rad = 2.0 * Math.PI * (cal.get(Calendar.HOUR_OF_DAY) + cal.get(Calendar.MINUTE) / 60.0) / 24.0;
          boolean chargingNight = isDeviceCharging(ctx) && computeCircadianTightness() >= 0.7;
          boolean audioActive = isAudioPlaying(ctx);

          gruModel.pushEvent(new double[] {
              dtLog,
              catRisk,
              unlockReflex ? 1.0 : 0.0,
              unlockReflex ? 0.8 : 0.3,
              Math.min(1.0, scrollRate / 8.0),
              scrollRate >= 5.0 ? 1.0 : 0.0,
              shortTrap ? 1.0 : 0.0,
              entropy,
              Math.sin(rad),
              Math.cos(rad),
              chargingNight ? 1.0 : 0.0,
              audioActive ? 1.0 : 0.0
          });
      }

      private static double computeSwitchEntropy() {
          if (recentSwitchPkgs.size() < 2) return 0.0;
          Map<String, Integer> counts = new HashMap<>();
          for (String p : recentSwitchPkgs) counts.put(p, counts.getOrDefault(p, 0) + 1);
          double n = recentSwitchPkgs.size();
          double h = 0.0;
          for (int c : counts.values()) {
              double p = c / n;
              h -= p * (Math.log(p) / Math.log(2.0));
          }
          return Math.min(1.0, h / 2.5);
      }

      private static double computeCircadianTightness() {
          Calendar cal = Calendar.getInstance();
          double h = cal.get(Calendar.HOUR_OF_DAY) + cal.get(Calendar.MINUTE) / 60.0;
          double diff = Math.abs(h - 2.75);
          if (diff > 12.0) diff = 24.0 - diff;
          double sleepCurve = Math.exp(-(diff * diff) / (2.0 * 2.6 * 2.6));
          double evening = (h >= 19.0 && h < 22.0) ? 0.52 : 0.0;
          return Math.min(1.0, Math.max(0.18, Math.max(sleepCurve, evening)));
      }

      public static boolean isUtilityOrExcluded(PackageManager pm, String pkg) {
          if (pkg == null || EXCLUDED_PACKAGES.contains(pkg)) return true;
          if (Build.VERSION.SDK_INT >= 26) {
              try {
                  ApplicationInfo info = pm.getApplicationInfo(pkg, 0);
                  if (info.category == ApplicationInfo.CATEGORY_PRODUCTIVITY
                          || info.category == ApplicationInfo.CATEGORY_MAPS) {
                      return true;
                  }
              } catch (Exception ignored) {}
          }
          return false;
      }

      private static double getCategoryPrior(PackageManager pm, String pkg) {
          if (Build.VERSION.SDK_INT >= 26) {
              try {
                  ApplicationInfo info = pm.getApplicationInfo(pkg, 0);
                  switch (info.category) {
                      case ApplicationInfo.CATEGORY_GAME:
                      case ApplicationInfo.CATEGORY_SOCIAL:
                      case ApplicationInfo.CATEGORY_VIDEO:
                          return 0.65;
                      case ApplicationInfo.CATEGORY_AUDIO:
                          return 0.45;
                      case ApplicationInfo.CATEGORY_PRODUCTIVITY:
                      case ApplicationInfo.CATEGORY_MAPS:
                          return 0.05;
                  }
              } catch (Exception ignored) {}
          }
          if (pkg.contains("youtube") || pkg.contains("tiktok") || pkg.contains("facebook")) return 0.65;
          return 0.30;
      }

      private static boolean isDeviceCharging(Context ctx) {
          Intent bat = ctx.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
          if (bat == null) return false;
          int status = bat.getIntExtra(BatteryManager.EXTRA_STATUS, -1);
          return status == BatteryManager.BATTERY_STATUS_CHARGING
                  || status == BatteryManager.BATTERY_STATUS_FULL;
      }

      private static boolean isAudioPlaying(Context ctx) {
          AudioManager am = (AudioManager) ctx.getSystemService(Context.AUDIO_SERVICE);
          return am != null && am.isMusicActive();
      }

      private static Set<String> getLauncherPackages(PackageManager pm) {
          Set<String> set = new HashSet<>();
          Intent intent = new Intent(Intent.ACTION_MAIN);
          intent.addCategory(Intent.CATEGORY_HOME);
          List<ResolveInfo> list = pm.queryIntentActivities(intent, 0);
          for (ResolveInfo ri : list) {
              if (ri.activityInfo != null) set.add(ri.activityInfo.packageName);
          }
          return set;
      }

      private static void pruneOld(AppState st, long now) {
          while (!st.opens.isEmpty() && now - st.opens.peekFirst() > MAX_EVENT_AGE_MS) {
              st.opens.removeFirst();
          }
      }

      private static double[] ftrlWeights() {
          double[] w = new double[META_DIM];
          for (int i = 0; i < META_DIM; i++) {
              if (Math.abs(ftrlZ[i]) <= FTRL_L1) {
                  w[i] = PRIOR_W[i];
              } else {
                  double sign = ftrlZ[i] < 0 ? -1.0 : 1.0;
                  double fw = -(ftrlZ[i] - sign * FTRL_L1) / ((FTRL_BETA + Math.sqrt(ftrlN[i])) / FTRL_ALPHA + FTRL_L2);
                  w[i] = PRIOR_W[i] + fw;
              }
          }
          return w;
      }

      private static double sigmoid(double x) {
          return 1.0 / (1.0 + Math.exp(-Math.max(-20.0, Math.min(20.0, x))));
      }

      private static double logit(double p) {
          double c = Math.max(1e-4, Math.min(1.0 - 1e-4, p));
          return Math.log(c / (1.0 - c));
      }
  }
EOF

cat << 'EOF' > "$PKG_DIR/MainActivity.java"
  package com.dulinhkho.v10;

  import android.os.Bundle;
  import com.getcapacitor.BridgeActivity;

  public class MainActivity extends BridgeActivity {
      @Override
      public void onCreate(Bundle savedInstanceState) {
          registerPlugin(PlusOneGatePlugin.class);
          super.onCreate(savedInstanceState);
      }
  }
EOF

cat << 'EOF' > "$PKG_DIR/PlusOneAccessibilityService.java"
  package com.dulinhkho.v10;

  import android.accessibilityservice.AccessibilityService;
  import android.content.Intent;
  import android.content.SharedPreferences;
  import android.view.accessibility.AccessibilityEvent;
  import android.view.accessibility.AccessibilityNodeInfo;

  import java.util.ArrayDeque;
  import java.util.Arrays;
  import java.util.Deque;
  import java.util.HashSet;
  import java.util.Set;

  public class PlusOneAccessibilityService extends AccessibilityService {

      private static final long SCROLL_WINDOW_MS = 10_000L;
      private static final long COOLDOWN_MS = 8_000L;
      private static final Set<String> SHORT_FEED_KEYWORDS = new HashSet<>(Arrays.asList(
              "shorts", "reels", "for you", "dành cho bạn", "xu hướng", "khám phá"
      ));

      private final Deque<Long> recentScrolls = new ArrayDeque<>();
      private String currentPkg = "";
      private long lastTriggerMs = 0L;

      @Override
      public void onAccessibilityEvent(AccessibilityEvent event) {
          if (event == null || event.getPackageName() == null) return;
          String pkg = event.getPackageName().toString();
          if (pkg.equals(getPackageName())) return;

          SharedPreferences prefs = getSharedPreferences(PlusOneGateService.PREFS, MODE_PRIVATE);
          if (prefs.getBoolean(PlusOneGateService.KEY_ALL_DONE, false)) return;
          if (System.currentTimeMillis() < prefs.getLong(PlusOneGateService.KEY_UNLOCK_UNTIL, 0L)) return;

          int type = event.getEventType();

          if (type == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED) {
              if (!pkg.equals(currentPkg)) {
                  currentPkg = pkg;
                  recentScrolls.clear();
                  PlusOneEnsembleEngine.AppEvaluation eval =
                          PlusOneEnsembleEngine.onForegroundSwitch(this, pkg);
                  if ("CAO".equals(eval.harmLabel) || eval.pHmmRelapse >= 0.68) {
                      triggerGate(pkg, eval);
                  }
              }
              return;
          }

          if (type == AccessibilityEvent.TYPE_VIEW_SCROLLED) {
              if (PlusOneEnsembleEngine.isUtilityOrExcluded(getPackageManager(), pkg)) return;
              long now = System.currentTimeMillis();
              recentScrolls.addLast(now);
              while (!recentScrolls.isEmpty() && now - recentScrolls.peekFirst() > SCROLL_WINDOW_MS) {
                  recentScrolls.removeFirst();
              }

              boolean shortTrap = false;
              AccessibilityNodeInfo root = getRootInActiveWindow();
              if (root != null) {
                  shortTrap = containsShortFeedSignal(root, 0);
              }

              PlusOneEnsembleEngine.onScrollBurst(this, pkg, recentScrolls.size(), shortTrap);
              PlusOneEnsembleEngine.AppEvaluation eval = PlusOneEnsembleEngine.evaluateApp(this, pkg);
              if ("CAO".equals(eval.harmLabel) || shortTrap || recentScrolls.size() >= 8) {
                  recentScrolls.clear();
                  triggerGate(pkg, eval);
              }
          }
      }

      private boolean containsShortFeedSignal(AccessibilityNodeInfo node, int depth) {
          if (node == null || depth > 5) return false;
          if (node.isSelected()) {
              CharSequence txt = node.getText();
              CharSequence desc = node.getContentDescription();
              if (matchesKeyword(txt) || matchesKeyword(desc)) return true;
          }
          int count = node.getChildCount();
          for (int i = 0; i < count; i++) {
              if (containsShortFeedSignal(node.getChild(i), depth + 1)) return true;
          }
          return false;
      }

      private boolean matchesKeyword(CharSequence cs) {
          if (cs == null) return false;
          String lower = cs.toString().toLowerCase();
          for (String kw : SHORT_FEED_KEYWORDS) {
              if (lower.contains(kw)) return true;
          }
          return false;
      }

      private void triggerGate(String targetPkg, PlusOneEnsembleEngine.AppEvaluation eval) {
          long now = System.currentTimeMillis();
          if (now - lastTriggerMs < COOLDOWN_MS) return;
          lastTriggerMs = now;

          SharedPreferences prefs = getSharedPreferences(PlusOneGateService.PREFS, MODE_PRIVATE);
          prefs.edit()
                  .putString(PlusOneGateService.KEY_LAST_TARGET_PKG, targetPkg)
                  .putFloat(PlusOneGateService.KEY_RT_HAWKES, (float) Math.max(1.0, eval.fastHawkes + 1.0))
                  .putFloat(PlusOneGateService.KEY_RT_RELAPSE_PROB, (float) eval.pHmmRelapse)
                  .putInt(PlusOneGateService.KEY_RT_HMM_STATE, eval.hmmState)
                  .apply();

          Intent i = new Intent(this, MainActivity.class);
          i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
          i.putExtra("plus_one_gate_triggered", true);
          i.putExtra("target_package", targetPkg);
          startActivity(i);
      }

      @Override
      public void onInterrupt() {}
  }
EOF

cat << 'EOF' > "$PKG_DIR/PlusOneGateService.java"
  package com.dulinhkho.v10;

  import android.app.Notification;
  import android.app.NotificationChannel;
  import android.app.NotificationManager;
  import android.app.Service;
  import android.app.usage.UsageEvents;
  import android.app.usage.UsageStatsManager;
  import android.content.BroadcastReceiver;
  import android.content.Context;
  import android.content.Intent;
  import android.content.IntentFilter;
  import android.content.SharedPreferences;
  import android.os.Build;
  import android.os.Handler;
  import android.os.IBinder;
  import android.os.Looper;
  import android.os.PowerManager;

  import java.util.HashMap;
  import java.util.List;
  import java.util.Map;

  public class PlusOneGateService extends Service {

      public static final String PREFS = "plus_one_gate_prefs";
      public static final String KEY_ALL_DONE = "all_done";
      public static final String KEY_UNLOCK_UNTIL = "unlock_until_ms";
      public static final String KEY_LAST_TARGET_PKG = "last_target_pkg";
      public static final String KEY_RT_HAWKES = "rt_hawkes";
      public static final String KEY_RT_HIGH_FREQ = "rt_high_freq";
      public static final String KEY_RT_BURST_B = "rt_burst_b";
      public static final String KEY_RT_AVG_SESSION = "rt_avg_session";
      public static final String KEY_RT_OPENS_TODAY = "rt_opens_today";
      public static final String KEY_RT_RELAPSE_PROB = "rt_relapse_prob";
      public static final String KEY_RT_HMM_STATE = "rt_hmm_state";
      public static final String KEY_SLEEP_CENTER_HOUR = "sleep_center_hour";

      private static final String CHANNEL_ID = "plus_one_gate_channel";
      private static final long POLL_MS = 1200L;
      private static final long HYSTERESIS_MS = 1500L;
      private static final long RESCAN_INTERVAL_MS = 60_000L;

      private final Handler handler = new Handler(Looper.getMainLooper());
      private final Map<String, PlusOneEnsembleEngine.AppEvaluation> blockedMap = new HashMap<>();
      private long lastScanMs = 0L;
      private String pendingPkg = "";
      private long pendingSinceMs = 0L;

      private final BroadcastReceiver screenReceiver = new BroadcastReceiver() {
          @Override
          public void onReceive(Context context, Intent intent) {
              if (intent == null) return;
              String action = intent.getAction();
              if (Intent.ACTION_USER_PRESENT.equals(action)) {
                  PlusOneEnsembleEngine.onDeviceUnlocked();
              } else if (Intent.ACTION_SCREEN_OFF.equals(action) && !pendingPkg.isEmpty()) {
                  PlusOneEnsembleEngine.onAppBackground(pendingPkg);
              }
          }
      };

      private final Runnable ticker = new Runnable() {
          @Override
          public void run() {
              try {
                  checkForegroundApp();
              } catch (Exception ignored) {}
              handler.postDelayed(this, POLL_MS);
          }
      };

      @Override
      public void onCreate() {
          super.onCreate();
          startAsForeground();
          IntentFilter filter = new IntentFilter();
          filter.addAction(Intent.ACTION_USER_PRESENT);
          filter.addAction(Intent.ACTION_SCREEN_OFF);
          registerReceiver(screenReceiver, filter);
          handler.post(ticker);
      }

      @Override
      public int onStartCommand(Intent intent, int flags, int startId) {
          return START_STICKY;
      }

      @Override
      public void onDestroy() {
          handler.removeCallbacks(ticker);
          try { unregisterReceiver(screenReceiver); } catch (Exception ignored) {}
          super.onDestroy();
      }

      @Override
      public IBinder onBind(Intent intent) {
          return null;
      }

      private void refreshBlockedApps(boolean force) {
          long now = System.currentTimeMillis();
          if (!force && (now - lastScanMs) < RESCAN_INTERVAL_MS && !blockedMap.isEmpty()) return;
          lastScanMs = now;
          List<PlusOneEnsembleEngine.AppEvaluation> list = PlusOneEnsembleEngine.scanAllHighHarmApps(this);
          blockedMap.clear();
          for (PlusOneEnsembleEngine.AppEvaluation e : list) {
              blockedMap.put(e.packageName, e);
          }
      }

      private void checkForegroundApp() {
          PowerManager pm = (PowerManager) getSystemService(POWER_SERVICE);
          if (pm != null && !pm.isInteractive()) return;

          SharedPreferences prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
          if (prefs.getBoolean(KEY_ALL_DONE, false)) return;
          long now = System.currentTimeMillis();
          if (now < prefs.getLong(KEY_UNLOCK_UNTIL, 0L)) return;

          refreshBlockedApps(false);
          String fgPkg = queryCurrentForegroundPackage(now);
          if (fgPkg == null || fgPkg.equals(getPackageName())) {
              pendingPkg = "";
              return;
          }

          PlusOneEnsembleEngine.AppEvaluation eval = blockedMap.get(fgPkg);
          if (eval == null) {
              eval = PlusOneEnsembleEngine.evaluateApp(this, fgPkg);
              if (!"CAO".equals(eval.harmLabel) && eval.pHmmRelapse < 0.68) {
                  pendingPkg = "";
                  return;
              }
          }

          if (!fgPkg.equals(pendingPkg)) {
              pendingPkg = fgPkg;
              pendingSinceMs = now;
              return;
          }
          if ((now - pendingSinceMs) < HYSTERESIS_MS) return;

          pendingPkg = "";
          int opens = prefs.getInt(KEY_RT_OPENS_TODAY, 0) + 1;
          prefs.edit()
                  .putString(KEY_LAST_TARGET_PKG, fgPkg)
                  .putFloat(KEY_RT_HAWKES, (float) Math.max(1.0, eval.fastHawkes + 1.0))
                  .putFloat(KEY_RT_HIGH_FREQ, (float) Math.min(1.0, eval.cusumScore / 5.0))
                  .putFloat(KEY_RT_RELAPSE_PROB, (float) eval.pHmmRelapse)
                  .putInt(KEY_RT_HMM_STATE, eval.hmmState)
                  .putInt(KEY_RT_OPENS_TODAY, opens)
                  .apply();

          Intent i = new Intent(this, MainActivity.class);
          i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
          i.putExtra("plus_one_gate_triggered", true);
          i.putExtra("target_package", fgPkg);
          startActivity(i);
      }

      private String queryCurrentForegroundPackage(long now) {
          UsageStatsManager usm = (UsageStatsManager) getSystemService(USAGE_STATS_SERVICE);
          if (usm == null) return null;
          UsageEvents events = usm.queryEvents(now - 10_000L, now);
          UsageEvents.Event ev = new UsageEvents.Event();
          String latest = null;
          while (events.hasNextEvent()) {
              events.getNextEvent(ev);
              if (ev.getEventType() == UsageEvents.Event.MOVE_TO_FOREGROUND) {
                  latest = ev.getPackageName();
              }
          }
          return latest;
      }

      private void startAsForeground() {
          if (Build.VERSION.SDK_INT >= 26) {
              NotificationChannel ch = new NotificationChannel(
                      CHANNEL_ID, "Plus One Bao Ve Tap Trung", NotificationManager.IMPORTANCE_LOW);
              NotificationManager nm = getSystemService(NotificationManager.class);
              if (nm != null) nm.createNotificationChannel(ch);
          }
          Notification.Builder b = Build.VERSION.SDK_INT >= 26
                  ? new Notification.Builder(this, CHANNEL_ID)
                  : new Notification.Builder(this);
          Notification notif = b
                  .setContentTitle("Plus One Ensemble")
                  .setContentText("Dang bao ve tap trung theo thoi gian thuc")
                  .setSmallIcon(android.R.drawable.ic_lock_idle_lock)
                  .setOngoing(true)
                  .build();
          startForeground(101, notif);
      }
  }
EOF

cat << 'EOF' > "$PKG_DIR/PlusOneGatePlugin.java"
  package com.dulinhkho.v10;

  import android.app.AppOpsManager;
  import android.content.Context;
  import android.content.Intent;
  import android.content.SharedPreferences;
  import android.net.Uri;
  import android.os.Build;
  import android.os.Process;
  import android.provider.Settings;

  import com.getcapacitor.JSArray;
  import com.getcapacitor.JSObject;
  import com.getcapacitor.Plugin;
  import com.getcapacitor.PluginCall;
  import com.getcapacitor.PluginMethod;
  import com.getcapacitor.annotation.CapacitorPlugin;

  import java.util.List;

  @CapacitorPlugin(name = "PlusOneGate")
  public class PlusOneGatePlugin extends Plugin {

      @PluginMethod
      public void ensurePermissions(PluginCall call) {
          Context ctx = getContext();
          boolean hasUsage = hasUsageStatsPermission(ctx);
          boolean hasOverlay = Build.VERSION.SDK_INT < 23 || Settings.canDrawOverlays(ctx);

          if (!hasUsage) {
              Intent i = new Intent(Settings.ACTION_USAGE_ACCESS_SETTINGS);
              i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
              ctx.startActivity(i);
          } else if (!hasOverlay) {
              Intent i = new Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                      Uri.parse("package:" + ctx.getPackageName()));
              i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
              ctx.startActivity(i);
          }

          if (hasUsage) {
              startMonitorService();
          }

          boolean launchedByGate = getActivity() != null && getActivity().getIntent() != null
                  && getActivity().getIntent().getBooleanExtra("plus_one_gate_triggered", false);

          JSObject res = new JSObject();
          res.put("usageAccess", hasUsage);
          res.put("overlay", hasOverlay);
          res.put("launchedByGate", launchedByGate);
          call.resolve(res);
      }

      @PluginMethod
      public void syncStudyState(PluginCall call) {
          boolean allDone = Boolean.TRUE.equals(call.getBoolean("allDone", false));
          getContext().getSharedPreferences(PlusOneGateService.PREFS, Context.MODE_PRIVATE)
                  .edit().putBoolean(PlusOneGateService.KEY_ALL_DONE, allDone).apply();
          call.resolve();
      }

      @PluginMethod
      public void notifyUnitCompleted(PluginCall call) {
          int rawMins = call.getInt("unlockMinutes", 15);
          int mins = Math.max(2, Math.min(45, rawMins));
          long unlockUntil = System.currentTimeMillis() + mins * 60_000L;

          Context ctx = getContext();
          SharedPreferences prefs = ctx.getSharedPreferences(PlusOneGateService.PREFS, Context.MODE_PRIVATE);
          String targetPkg = prefs.getString(PlusOneGateService.KEY_LAST_TARGET_PKG, null);
          prefs.edit()
                  .putLong(PlusOneGateService.KEY_UNLOCK_UNTIL, unlockUntil)
                  .remove(PlusOneGateService.KEY_LAST_TARGET_PKG)
                  .apply();

          PlusOneEnsembleEngine.onUnitCompletedReset();

          if (targetPkg != null && !targetPkg.isEmpty()) {
              Intent launch = ctx.getPackageManager().getLaunchIntentForPackage(targetPkg);
              if (launch != null) {
                  launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                  ctx.startActivity(launch);
              }
          }

          JSObject res = new JSObject();
          res.put("unlockUntilMs", unlockUntil);
          res.put("unlockMinutes", mins);
          call.resolve(res);
      }

      @PluginMethod
      public void getRealtimeOscillationContext(PluginCall call) {
          SharedPreferences prefs = getContext().getSharedPreferences(PlusOneGateService.PREFS, Context.MODE_PRIVATE);
          JSObject res = new JSObject();
          res.put("hawkesIntensity", prefs.getFloat(PlusOneGateService.KEY_RT_HAWKES, 1.0f));
          res.put("highFreqRatio", prefs.getFloat(PlusOneGateService.KEY_RT_HIGH_FREQ, 0.0f));
          res.put("burstinessB", prefs.getFloat(PlusOneGateService.KEY_RT_BURST_B, 0.0f));
          res.put("avgSessionMinutes", prefs.getFloat(PlusOneGateService.KEY_RT_AVG_SESSION, 5.0f));
          res.put("opensToday", prefs.getInt(PlusOneGateService.KEY_RT_OPENS_TODAY, 0));
          res.put("sleepCenterHour", prefs.getFloat(PlusOneGateService.KEY_SLEEP_CENTER_HOUR, 2.75f));
          res.put("relapseProb", prefs.getFloat(PlusOneGateService.KEY_RT_RELAPSE_PROB, 0.0f));
          res.put("hmmState", prefs.getInt(PlusOneGateService.KEY_RT_HMM_STATE, 0));
          call.resolve(res);
      }

      @PluginMethod
      public void getTopHabitApps(PluginCall call) {
          List<PlusOneEnsembleEngine.AppEvaluation> list = PlusOneEnsembleEngine.scanAllHighHarmApps(getContext());
          JSArray arr = new JSArray();
          for (PlusOneEnsembleEngine.AppEvaluation e : list) {
              JSObject obj = new JSObject();
              obj.put("packageName", e.packageName);
              obj.put("score", e.finalRisk * 100.0);
              obj.put("harmLevel", e.harmLabel);
              obj.put("relapseProb", e.pHmmRelapse);
              arr.put(obj);
          }
          JSObject res = new JSObject();
          res.put("apps", arr);
          call.resolve(res);
      }

      @Override
      protected void handleOnNewIntent(Intent intent) {
          super.handleOnNewIntent(intent);
          if (intent != null && intent.getBooleanExtra("plus_one_gate_triggered", false)) {
              intent.removeExtra("plus_one_gate_triggered");
              JSObject data = new JSObject();
              data.put("targetPackage", intent.getStringExtra("target_package"));
              notifyListeners("gateTriggered", data, true);
          }
      }

      private void startMonitorService() {
          Context ctx = getContext();
          Intent i = new Intent(ctx, PlusOneGateService.class);
          if (Build.VERSION.SDK_INT >= 26) {
              ctx.startForegroundService(i);
          } else {
              ctx.startService(i);
          }
      }

      private boolean hasUsageStatsPermission(Context ctx) {
          AppOpsManager appOps = (AppOpsManager) ctx.getSystemService(Context.APP_OPS_SERVICE);
          if (appOps == null) return false;
          int mode = Build.VERSION.SDK_INT >= 29
                  ? appOps.unsafeCheckOpNoThrow(AppOpsManager.OPSTR_GET_USAGE_STATS, Process.myUid(), ctx.getPackageName())
                  : appOps.checkOpNoThrow(AppOpsManager.OPSTR_GET_USAGE_STATS, Process.myUid(), ctx.getPackageName());
          return mode == AppOpsManager.MODE_ALLOWED;
      }
  }
EOF

cat << 'EOF' > android/app/src/main/res/xml/plus_one_accessibility.xml
<?xml version="1.0" encoding="utf-8"?>
<accessibility-service xmlns:android="http://schemas.android.com/apk/res/android"
    android:accessibilityEventTypes="typeWindowStateChanged|typeViewScrolled"
    android:accessibilityFeedbackType="feedbackGeneric"
    android:accessibilityFlags="flagReportViewIds|flagRetrieveInteractiveWindows"
    android:canRetrieveWindowContent="true"
    android:notificationTimeout="100" />
EOF

python3 - << 'PYEOF'
manifest_path = "android/app/src/main/AndroidManifest.xml"
with open(manifest_path, "r", encoding="utf-8") as f:
    m = f.read()

if "xmlns:tools=" not in m:
    m = m.replace("<manifest ", '<manifest xmlns:tools="http://schemas.android.com/tools" ', 1)

perms = '''
    <uses-permission android:name="android.permission.PACKAGE_USAGE_STATS" tools:ignore="ProtectedPermissions" />
    <uses-permission android:name="android.permission.SYSTEM_ALERT_WINDOW" />
    <uses-permission android:name="android.permission.FOREGROUND_SERVICE" />
    <uses-permission android:name="android.permission.FOREGROUND_SERVICE_SPECIAL_USE" />
    <uses-permission android:name="android.permission.POST_NOTIFICATIONS" />
'''
m = m.replace("<application", perms + "\n    <application", 1)

services = '''
    <service
        android:name=".PlusOneGateService"
        android:exported="false"
        android:foregroundServiceType="specialUse" />
    <service
        android:name=".PlusOneAccessibilityService"
        android:permission="android.permission.BIND_ACCESSIBILITY_SERVICE"
        android:exported="false">
        <intent-filter>
            <action android:name="android.accessibilityservice.AccessibilityService" />
        </intent-filter>
        <meta-data
            android:name="android.accessibilityservice"
            android:resource="@xml/plus_one_accessibility" />
    </service>
'''
m = m.replace("</application>", services + "\n    </application>", 1)

with open(manifest_path, "w", encoding="utf-8") as f:
    f.write(m)
PYEOF

npx cap sync android
