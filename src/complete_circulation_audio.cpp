#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// complete_circulation_audio.cpp
// 75.0s Sample-Exact Seamless Loop Audio Synthesizer (80 Heartbeats @ 64 BPM, 20 Breaths)
// All harmonic frequencies quantized to exact integer multiples of 1/DURATION
// and all envelopes computed via periodicDelta(t, t0, DURATION), ensuring
// sample 3,600,000 wraps back to sample 0 with ZERO click/pop and ZERO fade-out!
// ============================================================================

constexpr double PI = 3.14159265358979323846;
constexpr int SAMPLE_RATE = 48000;

inline double clampd(double x, double a, double b) { return std::max(a, std::min(b, x)); }
inline double smoothstepd(double e0, double e1, double x) {
    double t = clampd((x - e0) / std::max(e1 - e0, 1e-9), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

inline double quantizeFreq(double hz, double duration) {
    double k = std::max(1.0, std::round(hz * duration));
    return k / duration;
}

inline double periodicDelta(double t, double t0, double duration) {
    double d = std::fmod(t - t0, duration);
    if (d < 0.0) d += duration;
    return d;
}

// Periodic Spatial Heart Proximity across the 75.0s Double Circulation Loop:
// High (1.0) in LV (0-5s, 70.5-75s) & RA/RV (36-44s); Low (0.24) in Systemic Capillary (13-23s) & Pulmonary Capillary (50-60.5s)!
double evalPeriodicHeartProximity(double t) {
    if (t < 5.0)  return 1.0 - 0.15 * smoothstepd(3.2, 5.0, t);
    if (t < 13.0) return 0.85 - 0.61 * smoothstepd(5.0, 13.0, t);
    if (t < 23.0) return 0.24;
    if (t < 36.0) return 0.24 + 0.66 * smoothstepd(23.0, 36.0, t);
    if (t < 43.5) return 0.90 + 0.10 * std::sin((t - 36.0) / 7.5 * PI); // Right Heart (RA -> Tricuspid -> RV -> Pulm Valve)
    if (t < 50.0) return 0.90 - 0.62 * smoothstepd(43.5, 50.0, t);      // Pulmonary Arteries
    if (t < 60.5) return 0.28;                                           // Pulmonary Capillary & Alveoli
    if (t < 70.5) return 0.28 + 0.62 * smoothstepd(60.5, 70.5, t);      // Pulmonary Veins
    return 0.90 + 0.10 * smoothstepd(70.5, 73.5, t);                     // Left Atrium -> Mitral -> Left Ventricle (= 1.0 at 75.0s == 0.0s!)
}

double evalPeriodicHeartbeat(double t, double duration, int numBeats, double beatPeriod, double offset, double prox, double& outSys) {
    double sum = 0.0;
    outSys = 0.0;
    for (int b = 0; b < numBeats; ++b) {
        double tBeat = std::fmod(offset + b * beatPeriod, duration);
        // Accent major LV ejection (b == 0 -> t = 2.25s) & major RV ejection (t ~ 41.625s -> b == 42)
        double accent = (b == 0 || b == 42) ? 1.32 : 1.0;

        double d1 = periodicDelta(t, tBeat, duration);
        if (d1 < 0.32) {
            double env1 = std::sin(PI * std::min(d1 / 0.014, 1.0)) * std::exp(-d1 * 16.5);
            double lowSweep = 2.0 * PI * (68.0 * d1 + (112.0 / 26.0) * (1.0 - std::exp(-d1 * 26.0)));
            double body = 0.72 * std::sin(lowSweep) + (0.12 + 0.34 * prox) * std::sin(2.0 * PI * 138.0 * d1);
            sum += accent * env1 * body;
            outSys += env1;
        }

        double d2 = periodicDelta(t, tBeat + 0.29, duration);
        if (d2 < 0.26) {
            double env2 = std::sin(PI * std::min(d2 / 0.010, 1.0)) * std::exp(-d2 * 21.0);
            double sweep2 = 2.0 * PI * (88.0 * d2 + (128.0 / 30.0) * (1.0 - std::exp(-d2 * 30.0)));
            double snap = 0.62 * std::sin(sweep2) + (0.10 + 0.38 * prox) * std::sin(2.0 * PI * 168.0 * d2);
            sum += accent * 0.74 * env2 * snap;
            outSys += env2 * 0.6;
        }
    }
    return sum * (0.36 + 0.64 * prox);
}

inline double harpPianoTone(double dt, double freq) {
    if (dt < 0.0 || dt > 2.8) return 0.0;
    double attack = std::min(dt / 0.014, 1.0);
    double env = attack * std::exp(-dt * 1.95);
    return env * (std::sin(2.0 * PI * freq * dt)
                + 0.34 * std::sin(2.0 * PI * (freq * 2.0) * dt) * std::exp(-dt * 3.0)
                + 0.12 * std::sin(2.0 * PI * (freq * 3.0) * dt) * std::exp(-dt * 4.6));
}

inline double oxygenCrystalChime(double dt, double freq) {
    if (dt < 0.0 || dt > 2.5) return 0.0;
    double attack = std::min(dt / 0.008, 1.0);
    double env = attack * std::exp(-dt * 1.80);
    return env * (std::sin(2.0 * PI * freq * dt)
                + 0.28 * std::sin(2.0 * PI * (freq * 2.756) * dt) * std::exp(-dt * 4.4)
                + 0.18 * std::sin(2.0 * PI * (freq * 2.0) * dt) * std::exp(-dt * 2.7));
}

int main(int argc, char** argv) {
    std::string outWav = (argc > 1) ? argv[1] : "13_complete_circulation_75s.wav";
    double DURATION = (argc > 2) ? std::stod(argv[2]) : 75.0;
    int NUM_SAMPLES = static_cast<int>(std::round(SAMPLE_RATE * DURATION));

    int numBeats = 80; // 75.0s / 80 = 0.9375s (64 BPM)
    double beatPeriod = DURATION / numBeats;
    double ejectOffset = 2.25;

    // 10 Periodic Chord Regions x 7.5s = 75.0s (seamless harmonic wrap from region 9 -> region 0 Dm9!)
    double chordBass[10] = {
        73.42, 58.27, 65.41, 98.00, 58.27,
        73.42, 87.31, 65.41, 58.27, 55.00
    };
    double chords[10][4] = {
        {146.83, 220.00, 329.63, 349.23}, //  0.0 -  7.5s (LV & Aortic Ejection): Dm9
        {116.54, 174.61, 220.00, 293.66}, //  7.5 - 15.0s (Systemic Arteries -> Cap Entry): BbMaj7
        {196.00, 293.66, 329.63, 392.00}, // 15.0 - 22.5s (Systemic Capillary + Tissue Cells): Cadd9
        {146.83, 220.00, 233.08, 349.23}, // 22.5 - 30.0s (Systemic Venules & Veins): Gm9
        {116.54, 174.61, 261.63, 293.66}, // 30.0 - 37.5s (Vena Cava -> Right Atrium): BbMaj9
        {146.83, 220.00, 293.66, 349.23}, // 37.5 - 45.0s (Tricuspid -> RV -> Pulm Valve Ejection): Dm7
        {174.61, 261.63, 392.00, 440.00}, // 45.0 - 52.5s (Pulmonary Arteries -> Pulm Cap Entry): FMaj9
        {196.00, 261.63, 329.63, 440.00}, // 52.5 - 60.0s (Pulmonary Capillary + Breathing Alveoli!): C6/9 luminous!
        {116.54, 174.61, 220.00, 329.63}, // 60.0 - 67.5s (Oxygenated Pulmonary Veins): BbMaj9#11
        {110.00, 164.81, 220.00, 293.66}  // 67.5 - 75.0s (Left Atrium -> Mitral -> resolves seamlessly to 0.0s Dm9!): Asus4
    };

    for (int c = 0; c < 10; ++c) {
        chordBass[c] = quantizeFreq(chordBass[c], DURATION);
        for (int n = 0; n < 4; ++n) chords[c][n] = quantizeFreq(chords[c][n], DURATION);
    }

    struct NoteEvent { double time, freq, gain, pan; bool isCrystal; };
    std::vector<NoteEvent> events;
    auto addNote = [&](double t0, double hz, double gain, double pan, bool crystal) {
        events.push_back({std::fmod(t0 + DURATION, DURATION), quantizeFreq(hz, DURATION), gain, pan, crystal});
    };

    // LV Ejection run (t = 2.25s) & RV Pulmonary Ejection run (t = 41.62s)
    const double dmRun[8] = {146.83, 220.00, 293.66, 329.63, 349.23, 440.00, 587.33, 659.25};
    addNote(0.60, 293.66, 0.14, -0.25, false);
    addNote(1.40, 349.23, 0.15,  0.20, false);
    for (int i = 0; i < 8; ++i) {
        addNote(2.25 + i * 0.25, dmRun[i], 0.19, -0.45 + 0.90 * (i / 7.0), false);
        addNote(41.62 + i * 0.25, dmRun[i], 0.18, 0.45 - 0.90 * (i / 7.0), false);
    }

    // Fast Arterial Arpeggios: Systemic Arteries (5.0 - 12.8s) & Pulmonary Arteries (43.8 - 49.8s)
    const double artPat[8] = {233.08, 349.23, 440.00, 587.33, 523.25, 440.00, 349.23, 293.66};
    int idx = 0;
    for (double tN = 5.05; tN < 12.75; tN += beatPeriod * 0.5, ++idx) {
        addNote(tN, artPat[idx % 8], 0.16, -0.42 + 0.84 * ((idx % 8) / 7.0), false);
    }
    for (double tN = 43.85; tN < 49.75; tN += beatPeriod * 0.5, ++idx) {
        addNote(tN, artPat[idx % 8] * 1.12246, 0.16, -0.42 + 0.84 * ((idx % 8) / 7.0), false);
    }

    // Systemic Capillary Tissue-Cell O2 Release Crystal Chimes (13.2 - 22.8s)
    const double sysChimes[14] = {1046.50, 1174.66, 1318.51, 1567.98, 1318.51, 1174.66, 1046.50,
                                  880.00,  987.77,  1174.66, 1396.91, 1174.66, 1046.50, 880.00};
    for (int i = 0; i < 14; ++i) {
        double tC = 13.30 + i * 0.68;
        double pan = (i % 2 == 0) ? -0.52 : 0.52;
        addNote(tC, sysChimes[i], 0.13, pan, true);
        if (i % 2 == 0) addNote(tC + 0.18, sysChimes[i] * 0.25, 0.14, -pan * 0.5, false);
    }

    // Pulmonary Capillary Alveolar O2 Absorption Luminous Ascending Chimes (50.3 - 60.2s)
    const double pulmChimes[15] = {880.00, 1046.50, 1174.66, 1318.51, 1567.98, 1760.00, 1567.98, 1318.51,
                                   1046.50, 1318.51, 1567.98, 1760.00, 1975.53, 1567.98, 1318.51};
    for (int i = 0; i < 15; ++i) {
        double tC = 50.35 + i * 0.66;
        double pan = (i % 2 == 0) ? 0.54 : -0.54;
        addNote(tC, pulmChimes[i], 0.135, pan, true);
        if (i % 2 == 0) addNote(tC + 0.16, pulmChimes[i] * 0.25, 0.14, -pan * 0.5, false);
    }

    // Slow Spacious Venous Melodies: Systemic Veins (23.3 - 39.5s) & Pulmonary Veins + Mitral Return (60.8 - 74.3s)
    const double venNotes[12] = {233.08, 293.66, 349.23, 440.00, 523.25, 440.00,
                                 261.63, 329.63, 392.00, 523.25, 440.00, 293.66};
    for (int i = 0; i < 21; ++i) {
        addNote(23.35 + i * 0.78, venNotes[i % 12], 0.16, -0.35 + 0.70 * ((i % 6) / 5.0), false);
    }
    for (int i = 0; i < 18; ++i) {
        addNote(60.85 + i * 0.76, venNotes[(i + 6) % 12], 0.16, 0.35 - 0.70 * ((i % 6) / 5.0), false);
    }

    // Sample-Exact Periodic Fluid & Alveolar Breathing Harmonics (integer multiples of 1/DURATION!)
    std::mt19937 rng(2026);
    std::uniform_real_distribution<double> uPhase(0.0, 2.0 * PI);
    struct PeriodicPartial { double freq, ampLow, ampHigh, ampBreath, phL, phR; };
    std::vector<PeriodicPartial> partials;
    for (int idxP = 0; idxP < 240; ++idxP) {
        double rawF = 55.0 + idxP * 6.5;
        double f = quantizeFreq(rawF, DURATION);
        double lowBand    = std::exp(-std::pow((f - 140.0) / 95.0, 2.0));
        double highBand   = std::exp(-std::pow((f - 520.0) / 280.0, 2.0));
        double breathBand = std::exp(-std::pow((f - 820.0) / 360.0, 2.0)); // Soft airy alveolar inhalation murmur!
        partials.push_back({f, 0.0040 * lowBand, 0.0025 * highBand, 0.0016 * breathBand, uPhase(rng), uPhase(rng)});
    }

    std::vector<int16_t> pcm(NUM_SAMPLES * 2);

    for (int i = 0; i < NUM_SAMPLES; ++i) {
        double t = (static_cast<double>(i) / NUM_SAMPLES) * DURATION;
        double uLoop = static_cast<double>(i) / NUM_SAMPLES;

        double prox = evalPeriodicHeartProximity(t);
        double sysEnv = 0.0;
        double hb = evalPeriodicHeartbeat(t, DURATION, numBeats, beatPeriod, ejectOffset, prox, sysEnv);

        // Valve jets, arterial pulsatile swish, slow venous hum & pulmonary alveolar 20-breath respiration wave!
        double aorticJet    = smoothstepd(2.20, 2.48, t) * (1.0 - smoothstepd(3.60, 4.35, t));
        double pulmJet      = smoothstepd(41.45, 41.75, t) * (1.0 - smoothstepd(42.85, 43.55, t));
        double sysArtRush   = smoothstepd(4.6, 5.6, t) * (1.0 - smoothstepd(11.8, 13.1, t)) * (0.35 + 0.85 * sysEnv);
        double pulmArtRush  = smoothstepd(43.3, 44.3, t) * (1.0 - smoothstepd(48.8, 50.1, t)) * (0.35 + 0.85 * sysEnv);
        double venousHum    = (smoothstepd(23.0, 25.0, t) * (1.0 - smoothstepd(39.0, 41.0, t))
                             + smoothstepd(60.5, 62.5, t) * (1.0 - smoothstepd(72.5, 74.5, t))) * 0.40;
        double avInflow     = (smoothstepd(37.0, 38.0, t) * (1.0 - smoothstepd(39.8, 40.8, t))
                             + smoothstepd(71.5, 72.4, t) * (1.0 - smoothstepd(73.8, 74.7, t))) * 0.72;
        double alvBreathEnv = smoothstepd(49.5, 51.2, t) * (1.0 - smoothstepd(59.5, 61.2, t))
                            * (0.35 + 0.65 * (0.5 + 0.5 * std::sin(2.0 * PI * 20.0 * uLoop)));

        double lowGain  = 0.95 * (aorticJet + pulmJet) + 0.35 * (sysArtRush + pulmArtRush) + venousHum + avInflow;
        double highGain = 1.10 * (aorticJet + pulmJet) + 0.88 * (sysArtRush + pulmArtRush) + 0.18 * avInflow;

        double fluidL = 0.0, fluidR = 0.0;
        if (lowGain > 0.004 || highGain > 0.004 || alvBreathEnv > 0.004) {
            for (const auto& p : partials) {
                double amp = lowGain * p.ampLow + highGain * p.ampHigh + alvBreathEnv * p.ampBreath;
                fluidL += amp * std::sin(2.0 * PI * p.freq * t + p.phL);
                fluidR += amp * std::sin(2.0 * PI * p.freq * t + p.phR);
            }
        }

        // Periodic 10-Chord Orchestral Pad & Sub/Cello Bass (wraps region 9 -> region 0 seamlessly!)
        double padL = 0.0, padR = 0.0;
        double chordLen = DURATION / 10.0; // 7.5s
        for (int c = 0; c < 10; ++c) {
            double dt = periodicDelta(t, c * chordLen, DURATION);
            if (dt < chordLen + 0.9) {
                double fadeIn  = std::min(dt / 0.75, 1.0);
                double fadeOut = (dt > chordLen) ? std::max(0.0, 1.0 - (dt - chordLen) / 0.9) : 1.0;
                double env = fadeIn * fadeOut * (0.88 + 0.12 * sysEnv);

                double bassSig = 0.068 * env * (std::sin(2.0 * PI * chordBass[c] * t)
                               + 0.30 * std::sin(2.0 * PI * (chordBass[c] * 2.0) * t));
                padL += bassSig; padR += bassSig;

                for (int n = 0; n < 4; ++n) {
                    double sig = 0.042 * env * std::sin(2.0 * PI * chords[c][n] * t);
                    double pan = -0.36 + 0.24 * n;
                    padL += sig * std::sqrt(0.5 * (1.0 - pan));
                    padR += sig * std::sqrt(0.5 * (1.0 + pan));
                }
            }
        }

        // Periodic Note Events + Stereo Echo (wraps cleanly across t = 75.0s -> 0.0s!)
        double noteL = 0.0, noteR = 0.0;
        for (const auto& ev : events) {
            double dt = periodicDelta(t, ev.time, DURATION);
            if (dt < 2.7) {
                double sig = ev.gain * (ev.isCrystal ? oxygenCrystalChime(dt, ev.freq) : harpPianoTone(dt, ev.freq));
                noteL += sig * std::sqrt(0.5 * (1.0 - ev.pan));
                noteR += sig * std::sqrt(0.5 * (1.0 + ev.pan));
            }
            double dtEcho = periodicDelta(t, ev.time + 0.38, DURATION);
            if (dtEcho < 2.4) {
                double echo = (ev.gain * 0.36) * (ev.isCrystal ? oxygenCrystalChime(dtEcho, ev.freq) : harpPianoTone(dtEcho, ev.freq));
                double panE = -ev.pan * 0.85;
                noteL += echo * std::sqrt(0.5 * (1.0 - panE));
                noteR += echo * std::sqrt(0.5 * (1.0 + panE));
            }
        }

        double mixL = std::tanh((0.54 * hb + fluidL + padL + noteL) * 0.94);
        double mixR = std::tanh((0.54 * hb + fluidR + padR + noteR) * 0.94);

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

    std::cout << "[Audio 13] Synthesized sample-exact seamless " << DURATION << "s WAV -> " << outWav << "\n";
    return 0;
}
