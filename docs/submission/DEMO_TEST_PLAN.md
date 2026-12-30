# Physical demonstration test plan

**Status: READY TO USE; all new scenario results are NOT RUN.** Prior camera-capture checks are separate evidence; they do not constitute passes for the scenarios below. No physical scenarios were performed during this packaging phase.

## Fixed starting conditions

Use the default verified YOLOv8s checkpoint. Record date/time, tester, browser/desktop version, camera, resolution, subject distance, lighting/background and model hash. Start with confidence0.25,NMS IoU0.45,640px; browser JPEG85/180ms and temporal stabilization OFF. Keep these settings fixed through a session. Do not raise thresholds, hide predictions, or change models to manufacture passes. If investigating other settings later, start a separately labeled run and retain failures.

Use consenting participants. Keep the entire head in view; record close/medium/far distances where feasible. Capture screenshots or a short video showing actual predictions, class IDs/confidences and timestamps. Check browser and desktop independently; stop/release one camera consumer before using the other. Do not infer correctness from high confidence or stability. Uncertain is not a confirmed class or a third training class.

PASS for detection quality means all eligible visible heads in the planned scene are detected and correctly classified with sensible boxes. Missing heads,wrong classes,extra head predictions on objects,or stale boxes are failures for that trial. Record partial results rather than hiding them. Camera operation can pass even when classification fails; keep the two conclusions separate. Do not claim a sustained frame rate from a momentary display.

## Recording sheet

Session/date/time: ______  Tester: ______  Model SHA-256: ______
Device/browser/desktop: ______  Resolution/settings: ______
People/scene group IDs: ______  Lighting/background/distance: ______

## Scenario A: Person wearing a helmet

**Procedure:** One person wears a visible helmet; begin front-facing and still, then turn slightly.

| Field | Record |
|---|---|
| Expected result | The head/helmet region is detected as With Helmet (class0), with correctly placed box and unchanged model confidence. This does not certify chin-strap fit or safety compliance. |
| Actual browser result | NOT PERFORMED; fill after physical trial: ______ |
| Actual desktop result | NOT PERFORMED; fill after physical trial: ______ |
| Browser pass/fail | [ ] PASS / [ ] FAIL / [x] NOT RUN |
| Desktop pass/fail | [ ] PASS / [ ] FAIL / [x] NOT RUN |
| FPS / latency / duration | Browser: ______; Desktop: ______; observation duration: ______ |
| Evidence screenshot/video reference | Fill with actual saved file and timestamp: ______ |
| Notes,misses,false positives,uncertainty | ______ |

## Scenario B: Person without a helmet

**Procedure:** Use a clearly visible uncovered head, no helmet near the head; test front and side views.

| Field | Record |
|---|---|
| Expected result | The head is detected as Without Helmet (class1). A With Helmet label on the bare head is a false classification and must be recorded even when confidence is high. |
| Actual browser result | NOT PERFORMED; fill after physical trial: ______ |
| Actual desktop result | NOT PERFORMED; fill after physical trial: ______ |
| Browser pass/fail | [ ] PASS / [ ] FAIL / [x] NOT RUN |
| Desktop pass/fail | [ ] PASS / [ ] FAIL / [x] NOT RUN |
| FPS / latency / duration | Browser: ______; Desktop: ______; observation duration: ______ |
| Evidence screenshot/video reference | Fill with actual saved file and timestamp: ______ |
| Notes,misses,false positives,uncertainty | ______ |

## Scenario C: Helmet held, not worn

**Procedure:** Show an uncovered head while holding a helmet beside the body; then place the helmet on a table with the person still visible.

| Field | Record |
|---|---|
| Expected result | The uncovered head remains Without Helmet. Holding/placing a helmet does not establish wearing. Standalone helmets must not be counted as eligible heads; log any extra With Helmet box. Uncertain is recorded as abstention, not a confirmed correct result. |
| Actual browser result | NOT PERFORMED; fill after physical trial: ______ |
| Actual desktop result | NOT PERFORMED; fill after physical trial: ______ |
| Browser pass/fail | [ ] PASS / [ ] FAIL / [x] NOT RUN |
| Desktop pass/fail | [ ] PASS / [ ] FAIL / [x] NOT RUN |
| FPS / latency / duration | Browser: ______; Desktop: ______; observation duration: ______ |
| Evidence screenshot/video reference | Fill with actual saved file and timestamp: ______ |
| Notes,misses,false positives,uncertainty | ______ |

## Scenario D: Multiple people

**Procedure:** Two or more people,ideally one wearing a helmet and another without; vary spacing and cautiously cross positions.

| Field | Record |
|---|---|
| Expected result | Each visible head receives its own box,label,confidence. Do not combine identities or average unrelated objects. Log missed/duplicate boxes and label switches; ambiguity in optional stabilization is not a correct wearing verdict. |
| Actual browser result | NOT PERFORMED; fill after physical trial: ______ |
| Actual desktop result | NOT PERFORMED; fill after physical trial: ______ |
| Browser pass/fail | [ ] PASS / [ ] FAIL / [x] NOT RUN |
| Desktop pass/fail | [ ] PASS / [ ] FAIL / [x] NOT RUN |
| FPS / latency / duration | Browser: ______; Desktop: ______; observation duration: ______ |
| Evidence screenshot/video reference | Fill with actual saved file and timestamp: ______ |
| Notes,misses,false positives,uncertainty | ______ |

## Scenario E: Entry,exit and another person

**Procedure:** Person1 enters,holds still,leaves completely; pause with no visible heads; Person2 enters,then leaves.

| Field | Record |
|---|---|
| Expected result | New heads are detected from current frames. Boxes/counts clear when no heads remain. No old identity/class history should be inherited after disappearance. Record actual disappearance/clear times; do not assume a timing pass. Browser expiry is750ms without a new rendered response; normal removal occurs on the next empty detection response. |
| Actual browser result | NOT PERFORMED; fill after physical trial: ______ |
| Actual desktop result | NOT PERFORMED; fill after physical trial: ______ |
| Browser pass/fail | [ ] PASS / [ ] FAIL / [x] NOT RUN |
| Desktop pass/fail | [ ] PASS / [ ] FAIL / [x] NOT RUN |
| FPS / latency / duration | Browser: ______; Desktop: ______; observation duration: ______ |
| Evidence screenshot/video reference | Fill with actual saved file and timestamp: ______ |
| Notes,misses,false positives,uncertainty | ______ |

## Scenario F: Lighting and backgrounds

**Procedure:** Repeat A/B/C in normal diffuse light,dim light,and at least two backgrounds. Record exposure/glare and distance for each variant.

| Field | Record |
|---|---|
| Expected result | Record class correctness,misses,false positives and readability separately for each condition. Do not promise dim-light accuracy. A visible head with zero detections is a miss,not an empty-scene success. |
| Actual browser result | NOT PERFORMED; fill after physical trial: ______ |
| Actual desktop result | NOT PERFORMED; fill after physical trial: ______ |
| Browser pass/fail | [ ] PASS / [ ] FAIL / [x] NOT RUN |
| Desktop pass/fail | [ ] PASS / [ ] FAIL / [x] NOT RUN |
| FPS / latency / duration | Browser: ______; Desktop: ______; observation duration: ______ |
| Evidence screenshot/video reference | Fill with actual saved file and timestamp: ______ |
| Notes,misses,false positives,uncertainty | ______ |

## Scenario G: Camera reliability

**Procedure:** Start/stop twice;disconnect/revoke camera access where practical;restore device/permission and restart camera;close app while active.

| Field | Record |
|---|---|
| Expected result | Useful error message without crashing;camera tracks/device released;manual restart succeeds after reconnection;app exits cleanly. Laptop integrated cameras may not support physical unplugging: mark that subtest NOT VERIFIED,not PASS. Close unrelated camera apps first;do not terminate unrelated processes. |
| Actual browser result | NOT PERFORMED; fill after physical trial: ______ |
| Actual desktop result | NOT PERFORMED; fill after physical trial: ______ |
| Browser pass/fail | [ ] PASS / [ ] FAIL / [x] NOT RUN |
| Desktop pass/fail | [ ] PASS / [ ] FAIL / [x] NOT RUN |
| FPS / latency / duration | Browser: ______; Desktop: ______; observation duration: ______ |
| Evidence screenshot/video reference | Fill with actual saved file and timestamp: ______ |
| Notes,misses,false positives,uncertainty | ______ |

## Completion rule

Repeat rows for each trial/person/lighting condition; retain failed attempts. Do not pre-fill results from the existing screenshots. Have a human reviewer compare boxes and labels with the visible scene. Save the completed sheet as a new dated record, preserving this unused template. Summarize confirmed passes,failures,and untested items honestly before the viva.
