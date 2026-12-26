#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

constexpr double PI = 3.14159265358979323846;
constexpr int SAMPLE_RATE = 48000;
constexpr double BEAT_PERIOD  = 0.9375; // 64 BPM -> 48 beats over 45.0s
constexpr double EJECT_OFFSET = 2.80;   // Exact timestamp of Left Ventricular Systolic Ejection!

inline double clampd(double x, double a, double b) { return std::max(a, std::min(b, x)); }
inline double smoothstepd(double e0, double e1, double x) {
    double t = clampd((x - e0) / std::max(e1 - e0, 1e-9), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Spatial proximity to the heart across the 45.0s 5-Act Journey:
// Act 1 (0.0-5.5s LV/Aorta): 1.0 -> 0.85
// Act 2 (5.5-14.0s Arteries): 0.85 -> 0.24
// Act 3 (14.0-24.5s Capillary): 0.24 (distant muffled pulse)
// Act 4 (24.5-38.5s Extended 14s Venous Return): gradual return 0.24 -> 0.86
// Act 5 (38.5-45.0s Right Atrium & Tricuspid -> Right Ventricle): 0.86 -> 1.00
double evalHeartProximity(double t) {
    if (t < 5.5)  return 1.0 - 0.15 * smoothstepd(3.6, 5.5, t);
    if (t < 14.0) return 0.85 - 0.61 * smoothstepd(5.5, 14.0, t);
    if (t < 24.5) return 0.24;
    if (t < 38.5) return 0.24 + 0.62 * smoothstepd(24.5, 38.5, t);
    return 0.86 + 0.14 * smoothstepd(38.5, 41.5, t);
}

// Synchronized physiological "Lub-Dub" heartbeat with spatial distance filtering & ejection accent
double evalSpatialHeartbeat(double t, double prox, double& outSystoleEnv) {
    double sum = 0.0;
    outSystoleEnv = 0.0;

    for (int k = -3; k <= 45; ++k) {
        double tBeat = EJECT_OFFSET + k * BEAT_PERIOD;
        if (tBeat < -0.5 || tBeat > 45.2) continue;
        double accent = (k == 0) ? 1.35 : ((k < 0) ? 0.72 : 1.0);

        // S1 ("Lub"): ventricular contraction & AV valve closure
        double d1 = t - tBeat;
        if (d1 >= 0.0 && d1 < 0.32) {
            double env1 = std::sin(PI * std::min(d1 / 0.014, 1.0)) * std::exp(-d1 * 16.5);
            double lowSweep = 2.0 * PI * (68.0 * d1 + (112.0 / 26.0) * (1.0 - std::exp(-d1 * 26.0)));
            double body = 0.72 * std::sin(lowSweep) + (0.12 + 0.34 * prox) * std::sin(2.0 * PI * 138.0 * d1);
            sum += accent * env1 * body;
            outSystoleEnv += env1;
        }

        // S2 ("Dub"): semilunar valve closure (~0.29s after S1)
        double d2 = t - (tBeat + 0.29);
        if (d2 >= 0.0 && d2 < 0.26) {
            double env2 = std::sin(PI * std::min(d2 / 0.010, 1.0)) * std::exp(-d2 * 21.0);
            double sweep2 = 2.0 * PI * (88.0 * d2 + (128.0 / 30.0) * (1.0 - std::exp(-d2 * 30.0)));
            double snap = 0.62 * std::sin(sweep2) + (0.10 + 0.38 * prox) * std::sin(2.0 * PI * 168.0 * d2);
            sum += accent * 0.74 * env2 * snap;
            outSystoleEnv += env2 * 0.6;
        }
    }
    return sum * (0.36 + 0.64 * prox);
}

inline double harpPianoTone(double dt, double freq) {
    if (dt < 0.0 || dt > 2.8) return 0.0;
    double attack = std::min(dt / 0.014, 1.0);
    double env = attack * std::exp(-dt * 1.95);
    double s1 = std::sin(2.0 * PI * freq * dt);
    double s2 = 0.34 * std::sin(2.0 * PI * (freq * 2.0) * dt) * std::exp(-dt * 3.0);
    double s3 = 0.12 * std::sin(2.0 * PI * (freq * 3.0) * dt) * std::exp(-dt * 4.6);
    return env * (s1 + s2 + s3);
}

inline double oxygenCrystalChime(double dt, double freq) {
    if (dt < 0.0 || dt > 2.5) return 0.0;
    double attack = std::min(dt / 0.008, 1.0);
    double env = attack * std::exp(-dt * 1.80);
    double s1 = std::sin(2.0 * PI * freq * dt);
    double s2 = 0.28 * std::sin(2.0 * PI * (freq * 2.756) * dt) * std::exp(-dt * 4.4);
    double s3 = 0.18 * std::sin(2.0 * PI * (freq * 2.0) * dt) * std::exp(-dt * 2.7);
    return env * (s1 + s2 + s3);
}

int main(int argc, char** argv) {
    std::string outWav = (argc > 1) ? argv[1] : "12_systemic_circulation_45s.wav";
    double DURATION = (argc > 2) ? std::stod(argv[2]) : 45.0;
    int NUM_SAMPLES = static_cast<int>(std::round(SAMPLE_RATE * DURATION));

    // 5-Act Cinematic Harmonic Score over 45.0s:
    struct ChordCue {
        double tStart, tEnd;
        double bass;
        double notes[4];
    };
    const std::vector<ChordCue> cues = {
        {0.0,   5.5,  73.42, {146.83, 220.00, 329.63, 349.23}}, // Act 1 (LV & Aortic Ejection): Dm9
        {5.5,   9.8,  58.27, {116.54, 174.61, 220.00, 293.66}}, // Act 2a (Aorta & Y-Forks 1-2): BbMaj7
        {9.8,  14.0,  87.31, {174.61, 261.63, 392.00, 440.00}}, // Act 2b (Arterioles & Y-Forks 3-4): FMaj9
        {14.0, 19.3,  65.41, {196.00, 293.66, 329.63, 392.00}}, // Act 3a (Capillary Folded RBC Entry): Cadd9
        {19.3, 24.5,  98.00, {146.83, 220.00, 233.08, 349.23}}, // Act 3b (Capillary Venous Color Shift): Gm9
        {24.5, 29.2,  58.27, {116.54, 174.61, 261.63, 293.66}}, // Act 4a (Venules & Tributaries 1-2): BbMaj9
        {29.2, 34.0,  87.31, {174.61, 220.00, 261.63, 329.63}}, // Act 4b (Large Veins & Venous Valves): FMaj7
        {34.0, 38.5,  55.00, {110.00, 164.81, 220.00, 293.66}}, // Act 4c (Vena Cava -> Right Atrium): Asus4
        {38.5, 45.0,  73.42, {146.83, 220.00, 293.66, 329.63}}  // Act 5 (Right Atrium -> Tricuspid -> RV): Dm9/Dsus2
    };

    struct NoteEvent { double time, freq, gain, pan; bool isCrystal; };
    std::vector<NoteEvent> events;

    // Act 1 (0.0 - 5.5s): Quiet diastolic anticipation -> dramatic upward run at t = 2.80s Aortic Ejection!
    const double dmRun[8] = {146.83, 220.00, 293.66, 329.63, 349.23, 440.00, 587.33, 659.25};
    events.push_back({0.45, 293.66, 0.14, -0.25, false});
    events.push_back({1.25, 329.63, 0.14,  0.20, false});
    events.push_back({2.05, 349.23, 0.15, -0.15, false});
    for (int i = 0; i < 8; ++i) {
        events.push_back({2.80 + i * 0.28, dmRun[i], 0.19, -0.45 + 0.90 * (i / 7.0), false});
    }

    // Act 2 (5.5 - 14.0s): Brisk 8th-note arterial arpeggios matching fast pulsatile blood flow!
    const double artArp1[8] = {233.08, 349.23, 440.00, 587.33, 523.25, 440.00, 349.23, 293.66};
    const double artArp2[8] = {261.63, 349.23, 440.00, 659.25, 587.33, 523.25, 440.00, 349.23};
    double stepFast = BEAT_PERIOD * 0.5;
    int idx = 0;
    for (double tN = 5.60; tN < 13.80; tN += stepFast, ++idx) {
        const double* pat = (tN < 9.8) ? artArp1 : artArp2;
        double f = pat[idx % 8];
        events.push_back({tN, f, 0.16, -0.42 + 0.84 * ((idx % 8) / 7.0), false});
        if (idx % 4 == 0) events.push_back({tN, f * 1.5, 0.12, 0.0, false});
    }

    // Act 3 (14.0 - 24.5s): Slowest single-file Capillary + 15 shimmering O2 diffusion crystal chimes!
    const double capChimes[15] = {1046.50, 1174.66, 1318.51, 1567.98, 1318.51, 1174.66, 1046.50, 987.77,
                                  880.00,  932.33,  1174.66, 1396.91, 1174.66, 1046.50, 880.00};
    for (int i = 0; i < 15; ++i) {
        double tC = 14.30 + i * 0.67;
        double pan = (i % 2 == 0) ? (-0.55 + 0.1 * (i % 3)) : (0.55 - 0.1 * (i % 3));
        events.push_back({tC, capChimes[i], 0.13, pan, true});
        if (i % 2 == 0) events.push_back({tC + 0.18, capChimes[i] * 0.25, 0.14, -pan * 0.5, false});
    }

    // Act 4 (24.5 - 38.5s): Spacious 14-second slow Venous Return — warm, unhurried lyrical harp & cello-register melody!
    const double venNotes[18] = {
        233.08, 293.66, 349.23, 440.00, 523.25, 440.00,
        261.63, 329.63, 392.00, 523.25, 587.33, 440.00,
        220.00, 293.66, 329.63, 440.00, 392.00, 293.66
    };
    for (int i = 0; i < 18; ++i) {
        double tV = 24.75 + i * 0.76; // Calm, unhurried venous tempo (~half of arterial pace!)
        double f = venNotes[i];
        events.push_back({tV, f, 0.16, -0.38 + 0.76 * ((i % 6) / 5.0), false});
        if (i % 3 == 0) events.push_back({tV + 0.05, f * 0.5, 0.13, 0.0, false});
    }

    // Act 5 (38.5 - 45.0s): Cavernous Right Atrium -> Tricuspid Valve opening at 39.4s -> Peaceful RV resolution!
    const double rvFinal[8] = {293.66, 349.23, 440.00, 587.33, 659.25, 587.33, 440.00, 293.66};
    const double rvTimes[8] = {38.65,  39.40,  40.15,  40.90,  41.60,  42.35,  43.10,  43.75};
    for (int i = 0; i < 8; ++i) {
        events.push_back({rvTimes[i], rvFinal[i], 0.18, -0.28 + 0.08 * i, false});
    }

    std::mt19937 rng(2026);
    std::uniform_real_distribution<double> uPhase(0.0, 2.0 * PI);
    struct FluidPartial { double freq, ampLow, ampHigh, phL, phR; };
    std::vector<FluidPartial> partials;
    for (int k = 0; k < 220; ++k) {
        double f = 55.0 + k * 6.2;
        double lowBand  = std::exp(-std::pow((f - 140.0) / 95.0, 2.0));
        double highBand = std::exp(-std::pow((f - 520.0) / 280.0, 2.0));
        partials.push_back({f, 0.0042 * lowBand, 0.0026 * highBand, uPhase(rng), uPhase(rng)});
    }

    std::vector<int16_t> pcm(NUM_SAMPLES * 2);

    for (int i = 0; i < NUM_SAMPLES; ++i) {
        double t = (static_cast<double>(i) / NUM_SAMPLES) * 45.0;

        double prox = evalHeartProximity(t);
        double sysEnv = 0.0;
        double hb = evalSpatialHeartbeat(t, prox, sysEnv);

        // Physiological Valve & Flow Acoustics synchronized to 45s 5-Act landmarks:
        double aorticJet     = smoothstepd(2.76, 3.02, t) * (1.0 - smoothstepd(4.10, 4.90, t));
        double arterialRush  = smoothstepd(5.0, 6.2, t) * (1.0 - smoothstepd(12.6, 14.1, t)) * (0.35 + 0.85 * sysEnv);
        double venousHum     = smoothstepd(24.5, 26.8, t) * (1.0 - smoothstepd(42.5, 44.2, t)) * 0.40;
        double tricuspidFlow = smoothstepd(39.3, 40.4, t) * (1.0 - smoothstepd(42.2, 43.4, t)) * 0.78;

        double lowGain  = 0.95 * aorticJet + 0.35 * arterialRush + venousHum + tricuspidFlow;
        double highGain = 1.10 * aorticJet + 0.90 * arterialRush + 0.18 * tricuspidFlow;

        double fluidL = 0.0, fluidR = 0.0;
        if (lowGain > 0.005 || highGain > 0.005) {
            for (const auto& p : partials) {
                double amp = lowGain * p.ampLow + highGain * p.ampHigh;
                fluidL += amp * std::sin(2.0 * PI * p.freq * t + p.phL);
                fluidR += amp * std::sin(2.0 * PI * p.freq * t + p.phR);
            }
        }

        double padL = 0.0, padR = 0.0;
        for (const auto& c : cues) {
            if (t >= c.tStart - 0.9 && t <= c.tEnd + 1.0) {
                double fadeIn  = smoothstepd(c.tStart - 0.8, c.tStart + 0.6, t);
                double fadeOut = 1.0 - smoothstepd(c.tEnd - 0.5, c.tEnd + 0.9, t);
                double env = fadeIn * fadeOut * (0.88 + 0.12 * sysEnv);

                double bassSig = 0.068 * env * (std::sin(2.0 * PI * c.bass * t)
                               + 0.30 * std::sin(2.0 * PI * (c.bass * 2.0) * t));
                padL += bassSig;
                padR += bassSig;

                for (int n = 0; n < 4; ++n) {
                    double detune = 1.0 + ((n % 2 == 0) ? 0.0012 : -0.0012);
                    double sig = 0.038 * env * (std::sin(2.0 * PI * c.notes[n] * t)
                               + 0.45 * std::sin(2.0 * PI * c.notes[n] * detune * t));
                    double pan = -0.36 + 0.24 * n;
                    padL += sig * std::sqrt(0.5 * (1.0 - pan));
                    padR += sig * std::sqrt(0.5 * (1.0 + pan));
                }
            }
        }

        double noteL = 0.0, noteR = 0.0;
        for (const auto& ev : events) {
            double dt = t - ev.time;
            if (dt >= 0.0 && dt < 2.7) {
                double sig = ev.gain * (ev.isCrystal ? oxygenCrystalChime(dt, ev.freq) : harpPianoTone(dt, ev.freq));
                noteL += sig * std::sqrt(0.5 * (1.0 - ev.pan));
                noteR += sig * std::sqrt(0.5 * (1.0 + ev.pan));
            }
            double dtEcho = dt - 0.38;
            if (dtEcho >= 0.0 && dtEcho < 2.4) {
                double echo = (ev.gain * 0.36) * (ev.isCrystal ? oxygenCrystalChime(dtEcho, ev.freq) : harpPianoTone(dtEcho, ev.freq));
                double panE = -ev.pan * 0.85;
                noteL += echo * std::sqrt(0.5 * (1.0 - panE));
                noteR += echo * std::sqrt(0.5 * (1.0 + panE));
            }
        }

        double masterFade = smoothstepd(0.0, 0.45, t) * (1.0 - smoothstepd(43.95, 44.98, t));

        double mixL = (0.54 * hb + fluidL + padL + noteL) * masterFade;
        double mixR = (0.54 * hb + fluidR + padR + noteR) * masterFade;

        mixL = std::tanh(mixL * 0.94);
        mixR = std::tanh(mixR * 0.94);

        pcm[i * 2 + 0] = static_cast<int16_t>(clampd(mixL, -1.0, 1.0) * 32767.0);
        pcm[i * 2 + 1] = static_cast<int16_t>(clampd(mixR, -1.0, 1.0) * 32767.0);
    }

    std::ofstream f(outWav, std::ios::binary);
    uint32_t dataBytes = NUM_SAMPLES * 4;
    uint32_t riffSize = 36 + dataBytes;
    uint16_t audioFmt = 1, channels = 2, blockAlign = 4, bitsPerSample = 16;
    uint32_t fmtSize = 16, sampleRate = SAMPLE_RATE, byteRate = SAMPLE_RATE * 4;

    f.write("RIFF", 4); f.write(reinterpret_cast<char*>(&riffSize), 4);
    f.write("WAVEfmt ", 8); f.write(reinterpret_cast<char*>(&fmtSize), 4);
    f.write(reinterpret_cast<char*>(&audioFmt), 2); f.write(reinterpret_cast<char*>(&channels), 2);
    f.write(reinterpret_cast<char*>(&sampleRate), 4); f.write(reinterpret_cast<char*>(&byteRate), 4);
    f.write(reinterpret_cast<char*>(&blockAlign), 2); f.write(reinterpret_cast<char*>(&bitsPerSample), 2);
    f.write("data", 4); f.write(reinterpret_cast<char*>(&dataBytes), 4);
    f.write(reinterpret_cast<char*>(pcm.data()), dataBytes);

    std::cout << "[Audio] Synthesized 5-act synchronized " << DURATION << "s WAV -> " << outWav << "\n";
    return 0;
}
