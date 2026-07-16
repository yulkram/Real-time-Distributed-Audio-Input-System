import os
import sys
import json
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample

from beamforming import (
    detectSpeechActivity, computeSNRFromVAD, sampleRate
)

def loadWav(filepath):
    sr, data = wavfile.read(filepath)
    data = data.astype(np.float64) / 32768.0  #int16

    if sr != sampleRate:
        samples = int(len(data) * sampleRate / sr)
        data = resample(data, samples)
    return data

def computeSnrPercentile(audio, frameMs=20, noisePercentile=25):

    frameLength = int(frameMs * sampleRate / 1000)
    frames = len(audio) // frameLength
    if frames < 5:
        return 0.0

    frameEnergies = np.array([np.mean(audio[i * frameLength:(i + 1) * frameLength] ** 2)for i in range(frames)])

    speechThreshold = np.percentile(frameEnergies, 100 - noisePercentile)
    noiseThreshold = np.percentile(frameEnergies, noisePercentile)

    noiseMask = frameEnergies <= noiseThreshold
    speechMask = frameEnergies >= speechThreshold

    if np.any(speechMask) and np.any(noiseMask):
        speechPower = np.mean(frameEnergies[speechMask])
        noisePower = np.mean(frameEnergies[noiseMask])
        if noisePower > 1e-10 and speechPower > 1e-10:
            return float(10 * np.log10(speechPower / noisePower))
    return 0.0


def computeSnrPerchunk(audio, speech_labels, speech_pct):
    if 5.0 <= speech_pct <= 95.0:
        return computeSNRFromVAD(audio, speech_labels), "vad"
    else:
        return computeSnrPercentile(audio), "percentile"


def computeRms(audio):
    rms = float(np.sqrt(np.mean(audio ** 2)))
    return round(rms, 4)

def computeCrest(audio, rms):
    peak = float(np.max(np.abs(audio)))
    crestDb = 20.0 * np.log10(peak / (rms + 1e-10)) if rms > 1e-10 else 0.0
    return round(crestDb, 1)


def evaluateSession(sessionDir):
    logPath = os.path.join(sessionDir, "chunk_log.json")
    if not os.path.exists(logPath):
        print(f"ERROR: {logPath} not found")
        return None

    with open(logPath, "r") as f:
        logData = json.load(f)

    chunks = logData["chunks"]
    speakerDirs = logData.get("speaker_directions", {})

    results = {
        "session": logData.get("session", os.path.basename(sessionDir)),
        "total_chunks": len(chunks),
        "speaker_directions": speakerDirs,
        "per_chunk": [],
        "summary": {},
    }

    snriResults = {}
    for speaker in speakerDirs:
        snriResults[speaker] = {
            "closest_snr": [], "DAS": [], "MVDR": [],
            "rms_closest": [], "rms_das": [], "rms_mvdr": [],
            "crest_closest": [], "crest_das": [], "crest_mvdr": [],
        }

    for chunkInfo in chunks:
        chunkIdx = chunkInfo["chunk"]
        chunkResult = {"chunk": chunkIdx, "speakers": {}}

        for speaker in speakerDirs:
            formatedSpeakerName = speaker.replace(" ", "_").lower()
            prefix = f"chunk_{chunkIdx}_{formatedSpeakerName}"

            closestPath = None
            for phoneId in [0, 1, 2]:
                currentPath = os.path.join(sessionDir, f"{prefix}_closest_phone{phoneId}.wav")
                if os.path.exists(currentPath):
                    closestPath = currentPath
                    break

            dasPath = os.path.join(sessionDir, f"{prefix}_das.wav")
            mvdrPath = os.path.join(sessionDir, f"{prefix}_mvdr.wav")

            if not closestPath or not os.path.exists(dasPath) or not os.path.exists(mvdrPath):
                chunkResult["speakers"][speaker] = {
                    "status": "skipped",
                    "reason": "files missing",
                }
                continue

            closestAudio = loadWav(closestPath)
            dasAudio = loadWav(dasPath)
            mvdrAudio = loadWav(mvdrPath)

            speechPercentage, vadLabels = detectSpeechActivity(closestAudio)

            snrClosest, methodUsed = computeSnrPerchunk(closestAudio, vadLabels, speechPercentage)
            snrDAS, _ = computeSnrPerchunk(dasAudio, vadLabels, speechPercentage)
            snrMVDR, _ = computeSnrPerchunk(mvdrAudio, vadLabels, speechPercentage)

            rmsClosest = computeRms(closestAudio)
            rmsDAS = computeRms(dasAudio)
            rmsMVDR = computeRms(mvdrAudio)

            crestClosest = computeCrest(closestAudio, rmsClosest)
            crestDAS = computeCrest(dasAudio, rmsDAS)
            crestMVDR = computeCrest(mvdrAudio, rmsMVDR)

            snri_das = round(snrDAS - snrClosest, 2)
            snri_mvdr = round(snrMVDR - snrClosest, 2)

            best = "Closest"
            if snri_das >= snri_mvdr and snri_das > 0:
                best = "DAS"
            elif snri_mvdr > snri_das and snri_mvdr > 0:
                best = "MVDR"

            chunkResult["speakers"][speaker] = {
                "status": "evaluated",
                "snr_method": methodUsed,
                "speech_pct": round(speechPercentage, 1),
                "snr_closest_db": round(snrClosest, 2),
                "snr_das_db": round(snrDAS, 2),
                "snr_mvdr_db": round(snrMVDR, 2),
                "snri_das_db": snri_das,
                "snri_mvdr_db": snri_mvdr,
                "rms_closest": rmsClosest,
                "rms_das": rmsDAS,
                "rms_mvdr": rmsMVDR,
                "crest_closest_db": crestClosest,
                "crest_das_db": crestDAS,
                "crest_mvdr_db": crestMVDR,
                "best_method": best,
            }

            snriResults[speaker]["DAS"].append(snri_das)
            snriResults[speaker]["MVDR"].append(snri_mvdr)
            snriResults[speaker]["closest_snr"].append(snrClosest)
            snriResults[speaker]["rms_closest"].append(rmsClosest)
            snriResults[speaker]["rms_das"].append(rmsDAS)
            snriResults[speaker]["rms_mvdr"].append(rmsMVDR)
            snriResults[speaker]["crest_closest"].append(crestClosest)
            snriResults[speaker]["crest_das"].append(crestDAS)
            snriResults[speaker]["crest_mvdr"].append(crestMVDR)

        results["per_chunk"].append(chunkResult)

    for speaker in speakerDirs:
        closestResults = snriResults[speaker]["closest_snr"]
        dasResults = snriResults[speaker]["DAS"]
        mvdrResults = snriResults[speaker]["MVDR"]

        if not closestResults:
            print(f"\n  {speaker}: no valid chunks")
            results["summary"][speaker] = {"valid_chunks": 0}
            continue

        closestArray = np.array(closestResults)
        dasArray = np.array(dasResults)
        mvdrArray = np.array(mvdrResults)
        rmsClosestArray = np.array(snriResults[speaker]["rms_closest"])
        rmsDasArray = np.array(snriResults[speaker]["rms_das"])
        rmsMvdrArray = np.array(snriResults[speaker]["rms_mvdr"])
        crestClosestArray = np.array(snriResults[speaker]["crest_closest"])
        crestDasArray = np.array(snriResults[speaker]["crest_das"])
        crestMvdrArray = np.array(snriResults[speaker]["crest_mvdr"])

        summary = {
            "valid_chunks": len(closestResults),
            "input_snr_mean_db": round(float(np.mean(closestArray)), 2),
            "input_snr_std_db": round(float(np.std(closestArray)), 2),
            "snri_das_mean_db": round(float(np.mean(dasArray)), 2),
            "snri_das_std_db": round(float(np.std(dasArray)), 2),
            "snri_das_median_db": round(float(np.median(dasArray)), 2),
            "snri_mvdr_mean_db": round(float(np.mean(mvdrArray)), 2),
            "snri_mvdr_std_db": round(float(np.std(mvdrArray)), 2),
            "snri_mvdr_median_db": round(float(np.median(mvdrArray)), 2),
            "das_positive_pct": round(float(np.mean(dasArray > 0) * 100), 1),
            "mvdr_positive_pct": round(float(np.mean(mvdrArray > 0) * 100), 1),
            "rms_closest_mean": round(float(np.mean(rmsClosestArray)), 4),
            "rms_das_mean": round(float(np.mean(rmsDasArray)), 4),
            "rms_mvdr_mean": round(float(np.mean(rmsMvdrArray)), 4),
            "crest_closest_mean_db": round(float(np.mean(crestClosestArray)), 1),
            "crest_das_mean_db": round(float(np.mean(crestDasArray)), 1),
            "crest_mvdr_mean_db": round(float(np.mean(crestMvdrArray)), 1),
            "best_method_counts": {
                "Closest": int(np.sum((dasArray <= 0) & (mvdrArray <= 0))),
                "DAS": int(np.sum((dasArray > 0) & (dasArray >= mvdrArray))),
                "MVDR": int(np.sum((mvdrArray > 0) & (mvdrArray > dasArray))),
            },
        }
        results["summary"][speaker] = summary
    return results


def main():
    if len(sys.argv) < 2:
        if os.path.exists("liveOutput"):
            for d in sorted(os.listdir("liveOutput")):
                full = os.path.join("liveOutput", d)
                if os.path.isdir(full) and os.path.exists(os.path.join(full, "chunk_log.json")):
                    print(f"  liveOutput/{d}")
        sys.exit(1)

    sessionDir = sys.argv[1]

    if not os.path.isdir(sessionDir):
        print(f"ERROR: {sessionDir} is not a directory")
        sys.exit(1)

    results = evaluateSession(sessionDir)

    if results is None:
        sys.exit(1)

    output_path = os.path.join(sessionDir, "snri_evaluation.json")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")

if __name__ == "__main__":
    main()