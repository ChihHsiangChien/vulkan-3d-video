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

inline double quantizeFreq(double hz, double duration) {
    double k = std::max(1.0, std::round(hz * duration));
    return k / duration;
}

inline double periodicDelta(double t, double t0, double duration) {
    double d = std::fmod(t - t0, duration);
    if (d < 0.0) d += duration;
    return d;
}

// Clear, punchy, speaker-audible physiological "lub-dub" heartbeat
double heartbeatSample(double t, double duration, int numBeats, double beatPeriod, double& outMod) {
    double sum = 0.0;
    outMod = 0.0;
    for (int b = 0; b < numBeats; ++b) {
        double t0 = b * beatPeriod;

        // "Lub" (S1): pitch-swept thump (190 Hz -> 75 Hz) + chest resonance (125 Hz)
        double d1 = periodicDelta(t, t0, duration);
        if (d1 < 0.28) {
            double env1 = std::sin(PI * std::min(d1 / 0.012, 1.0)) * std::exp(-d1 * 18.0);
            double phase1 = 2.0 * PI * (75.0 * d1 + (115.0 / 28.0) * (1.0 - std::exp(-d1 * 28.0)));
            sum += env1 * (0.65 * std::sin(phase1) + 0.35 * std::sin(2.0 * PI * 135.0 * d1));
            outMod += env1;
        }

        // "Dub" (S2): crisper, slightly higher (~0.25s after S1)
        double d2 = periodicDelta(t, t0 + 0.25, duration);
        if (d2 < 0.24) {
            double env2 = std::sin(PI * std::min(d2 / 0.010, 1.0)) * std::exp(-d2 * 22.0);
            double phase2 = 2.0 * PI * (92.0 * d2 + (135.0 / 32.0) * (1.0 - std::exp(-d2 * 32.0)));
            sum += 0.72 * env2 * (0.60 * std::sin(phase2) + 0.40 * std::sin(2.0 * PI * 165.0 * d2));
            outMod += env2 * 0.7;
        }
    }
    return sum;
}

// Warm felt-piano / harp-like musical tone with natural harmonics
inline double pianoTone(double dt, double freq) {
    if (dt < 0.0 || dt > 2.2) return 0.0;
    double attack = std::min(dt / 0.012, 1.0);
    double env = attack * std::exp(-dt * 2.4);
    double s1 = std::sin(2.0 * PI * freq * dt);
    double s2 = 0.38 * std::sin(2.0 * PI * (freq * 2.0) * dt) * std::exp(-dt * 3.5);
    double s3 = 0.14 * std::sin(2.0 * PI * (freq * 3.0) * dt) * std::exp(-dt * 5.0);
    double s4 = 0.05 * std::sin(2.0 * PI * (freq * 4.0) * dt) * std::exp(-dt * 7.0);
    return env * (s1 + s2 + s3 + s4);
}

int main(int argc, char** argv) {
    std::string outWav = (argc > 1) ? argv[1] : "blood_loop_30s.wav";
    double DURATION = (argc > 2) ? std::stod(argv[2]) : 30.0;
    int NUM_SAMPLES = static_cast<int>(std::round(SAMPLE_RATE * DURATION));

    // 8 bars of 4/4 at 64 BPM -> 32 beats over 30.0s (beatPeriod = 0.9375s)
    int numBeats = 32;
    double beatPeriod = DURATION / numBeats;

    // 4-Chord Cinematic Progression (2 bars = 8 beats per chord):
    // Bar 1-2: Dm9   (D3, A3, E4, F4)
    // Bar 3-4: BbMaj7(Bb2, F3, A3, D4)
    // Bar 5-6: FMaj9 (F3, C4, G4, A4)
    // Bar 7-8: Cadd9 (C3, G3, D4, E4)
    double chords[4][4] = {
        {146.83, 220.00, 329.63, 349.23}, // Dm9
        {116.54, 174.61, 220.00, 293.66}, // BbMaj7
        {174.61, 261.63, 392.00, 440.00}, // FMaj9
        {130.81, 196.00, 293.66, 329.63}  // Cadd9
    };

    // Expressive 16th/8th-note arpeggio + lyrical melody notes (16 steps per 2-bar chord = 64 steps total)
    double arpPattern[4][8] = {
        {293.66, 440.00, 523.25, 659.25, 587.33, 523.25, 440.00, 349.23}, // Dm9 arpeggio
        {233.08, 349.23, 440.00, 587.33, 523.25, 440.00, 349.23, 293.66}, // BbMaj7
        {349.23, 523.25, 659.25, 783.99, 698.46, 659.25, 523.25, 440.00}, // FMaj9
        {261.63, 392.00, 523.25, 659.25, 587.33, 523.25, 392.00, 329.63}  // Cadd9
    };

    double melodyNotes[16] = {
        587.33, 659.25, 698.46, 659.25, // Bar 1-2: D5 E5 F5 E5
        587.33, 523.25, 440.00, 587.33, // Bar 3-4: D5 C5 A4 D5
        698.46, 783.99, 880.00, 783.99, // Bar 5-6: F5 G5 A5 G5
        659.25, 587.33, 523.25, 440.00  // Bar 7-8: E5 D5 C5 A4
    };

    // Quantize all frequencies to exact integer multiples of 1/DURATION for sample-exact loop
    for (int c = 0; c < 4; ++c) {
        for (int n = 0; n < 4; ++n) chords[c][n] = quantizeFreq(chords[c][n], DURATION);
        for (int n = 0; n < 8; ++n) arpPattern[c][n] = quantizeFreq(arpPattern[c][n], DURATION);
    }
    for (int m = 0; m < 16; ++m) melodyNotes[m] = quantizeFreq(melodyNotes[m], DURATION);

    // Light, airy bloodstream shimmer (much cleaner, non-muddy)
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> uPhase(0.0, 2.0 * PI);
    struct NoiseHarmonic { double freq, amp, phaseL, phaseR; };
    std::vector<NoiseHarmonic> fluidHarmonics;
    int kMin = static_cast<int>(180.0 * DURATION);
    int kMax = static_cast<int>(1400.0 * DURATION);
    int kStep = std::max(1, static_cast<int>(std::round(DURATION * 2.0)));
    for (int k = kMin; k <= kMax; k += kStep) {
        double f = static_cast<double>(k) / DURATION;
        double bp = (f * f) / (f * f + 240.0 * 240.0) / (1.0 + std::pow(f / 650.0, 2.0));
        fluidHarmonics.push_back({f, 0.0028 * bp, uPhase(rng), uPhase(rng)});
    }

    std::vector<int16_t> pcm(NUM_SAMPLES * 2);

    for (int i = 0; i < NUM_SAMPLES; ++i) {
        double t = static_cast<double>(i) / SAMPLE_RATE;

        // 1. Punchy Heartbeat
        double hbMod = 0.0;
        double hb = heartbeatSample(t, DURATION, numBeats, beatPeriod, hbMod);

        // 2. Smooth 4-chord warm synth strings/pad with crossfaded chord transitions
        double padL = 0.0, padR = 0.0;
        double chordLen = DURATION / 4.0; // 7.5s per chord
        for (int c = 0; c < 4; ++c) {
            double dt = periodicDelta(t, c * chordLen, DURATION);
            if (dt < chordLen + 0.8) {
                double fadeIn = std::min(dt / 0.6, 1.0);
                double fadeOut = (dt > chordLen) ? std::max(0.0, 1.0 - (dt - chordLen) / 0.8) : 1.0;
                double env = fadeIn * fadeOut * (0.85 + 0.15 * hbMod);
                for (int n = 0; n < 4; ++n) {
                    double tone = 0.048 * env * std::sin(2.0 * PI * chords[c][n] * t);
                    double pan = (n % 2 == 0) ? -0.35 : 0.35;
                    padL += tone * std::sqrt(0.5 * (1.0 - pan));
                    padR += tone * std::sqrt(0.5 * (1.0 + pan));
                }
            }
        }

        // 3. Flowing 8th-note Piano/Harp Arpeggio (64 notes over 30s) + Stereo Echo
        double arpL = 0.0, arpR = 0.0;
        double arpStepDur = beatPeriod * 0.5; // 8th notes
        for (int s = 0; s < 64; ++s) {
            int chordIdx = s / 16;
            double f = arpPattern[chordIdx][s % 8];
            double dt = periodicDelta(t, s * arpStepDur, DURATION);
            if (dt < 1.8) {
                double tone = 0.15 * pianoTone(dt, f);
                double pan = -0.45 + 0.90 * ((s % 8) / 7.0);
                arpL += tone * std::sqrt(0.5 * (1.0 - pan));
                arpR += tone * std::sqrt(0.5 * (1.0 + pan));
            }
            // Subtle ping-pong delay (+0.375s)
            double dtEcho = periodicDelta(t, s * arpStepDur + beatPeriod * 0.375, DURATION);
            if (dtEcho < 1.6) {
                double echo = 0.055 * pianoTone(dtEcho, f);
                double panE = 0.45 - 0.90 * ((s % 8) / 7.0);
                arpL += echo * std::sqrt(0.5 * (1.0 - panE));
                arpR += echo * std::sqrt(0.5 * (1.0 + panE));
            }
        }

        // 4. Lyrical Top Melody (16 notes, every 2 beats)
        double melL = 0.0, melR = 0.0;
        for (int m = 0; m < 16; ++m) {
            double dt = periodicDelta(t, m * beatPeriod * 2.0, DURATION);
            if (dt < 2.2) {
                double tone = 0.22 * pianoTone(dt, melodyNotes[m]);
                melL += tone * 0.72;
                melR += tone * 0.70;
            }
        }

        // 5. Subtle Airy Bloodstream Swish
        double fluidL = 0.0, fluidR = 0.0;
        for (const auto& h : fluidHarmonics) {
            fluidL += h.amp * std::sin(2.0 * PI * h.freq * t + h.phaseL);
            fluidR += h.amp * std::sin(2.0 * PI * h.freq * t + h.phaseR);
        }
        double fluidGain = 0.35 + 0.65 * hbMod;

        double mixL = 0.46 * hb + padL + arpL + melL + fluidL * fluidGain;
        double mixR = 0.46 * hb + padR + arpR + melR + fluidR * fluidGain;

        mixL = std::tanh(mixL * 0.92);
        mixR = std::tanh(mixR * 0.92);

        pcm[i * 2 + 0] = static_cast<int16_t>(std::clamp(mixL, -1.0, 1.0) * 32767.0);
        pcm[i * 2 + 1] = static_cast<int16_t>(std::clamp(mixR, -1.0, 1.0) * 32767.0);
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

    std::cout << "[Audio] Synthesized " << DURATION << "s musical + heartbeat WAV -> " << outWav << "\n";
    return 0;
}
