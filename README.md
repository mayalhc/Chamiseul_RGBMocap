# RGB MoCap

> ## Release notes
>
> **Latest update: run `install.cmd` after you update.** Run it once after every
> `update.cmd` / `git pull`, before launching the app. If it was skipped, the app can
> stop at launch with "Run install.cmd before launching".
>
> - **Motion Correction runs on older CPUs.** The correction module no longer needs
>   AVX, so processors without it (older Xeons, for example) no longer fail with
>   "DLL initialization routine failed". A failed load now names the CPU and the fix.
> - **Merged the latest upstream:** RIFE frame interpolation, UE5 Manny/Quinn FBX
>   export, Message Bus Live Link, the tabbed Model Manager and remembered export options.
> - **3ds Max:** one character per person on screen. The app only sends the motion and
>   answers a Bake request; keyframes (Record, Bake, delete keys, person assignment) are
>   made from the RGB MoCap menu inside 3ds Max, from the separately distributed plug-in.
> - **Live Link:** planted feet stay planted in Unreal, Blender and 3ds Max, and a
>   shared floor placement is applied to every person.

![RGB MoCap workspace showing video tracking and a 3D motion preview](docs/images/rgbmocap-workspace.png)

A native Windows app that turns video into editable human animation. Review and
export motion with AI processing running locally.

[User Guide](docs/USER_GUIDE.md) · [Model Guides](docs/models/README.md) · [CLI Guide](docs/CLI.md) · [FlowHMR commercial motion settings](#flowhmr-motion-for-commercial-projects)

> **Fork notice.** This is a community fork of
> [creatorchamiseul/toyxyz_RGBMocap](https://github.com/creatorchamiseul/toyxyz_RGBMocap)
> (original project by toyxyz: [toyxyz/toyxyz_RGBMocap](https://github.com/toyxyz/toyxyz_RGBMocap)).
> All credit for the core application belongs to its authors. This page lists
> what this fork changes and adds. The original code stays under its MIT
> license; model weights and third-party code keep their own licenses
> (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
>
> **Licenses:** the Blender add-on (`blender_addon/`) is original work by Chamiseul under
> **GPL-3.0-or-later** ([blender_addon/LICENSE](blender_addon/LICENSE)). The Cascadeur live link
> is original work by Chamiseul under the **MIT** license ([LICENSE](LICENSE)).

## What this fork changes

Based on upstream `main` at commit `ef05127`, which already includes multi-camera
support, MAMMA, PromptHMR and PEAR. Everything below is in this fork and not in
that tree.

### Live Link to Blender and Cascadeur
- **Blender add-on `rgbmocap_bridge`** ([blender_addon/](blender_addon/)): streams the app's
  pose into a live Blender scene, loads a base character, and imports/exports bodies.
  Long project paths no longer break *Load Base Character* on Windows.
- **Cascadeur live link** (`mocap/cascadeur_link.py`, `cascadeur_receiver.py`): drives the open
  Cascadeur character, now including characters in **Rig Mode** (driven through the rig
  points, because the rig undoes direct joint writes). Verified on a rigged scene at a median
  0.1-0.3 degree bone-direction difference.
- **Live preview sources**: webcam preview/capture dialog, and a **web video link** (including
  pages that only play a video in a browser) as the live source.
- Live character, channel and solver modules (`mocap/live_*.py`) with end-to-end check tools in `tools/`.

### Ground and floor
- **Floor Height defaults to 0** and is editable; typing a value turns *Auto Floor Height* off,
  so exports land on Y = 0 in other tools.
- **Floor reference board** (`mocap/floor_board.py`): a printed, measured ground plane instead of
  one inferred from foot contacts. Plus continuous local ground height for long clips
  (`ground_track.py`) and camera-motion advice (`camera_motion.py`).

### Motion quality
- **Occlusion fill** and detection-gap detection: frames where the person detector lost the actor
  are rebuilt instead of coming from the body prior.
- Source video **audio plays with the preview**.
- 2D keypoint preview and a backfill tool for older projects.

### Characters and retargeting
- Mixamo character retarget fixes, a **Follow Source** option, a **Character Bones** overlay,
  finger retargeting (`retarget/fingers.py`), and a Display menu.
- FBX writer/binder and Blender bake updates, long-path-safe retarget export.

### Models and setup
- **Model Manager sign-in helpers** (`mocap/model_signin.py`): *Open Download Page & Auto-Import*
  watches your Downloads folder, validates the file you fetched while signed in to the provider,
  stores it in the right `models/` folder and removes the original. An optional *Auto Download*
  posts your own provider login for one request; it is never stored. No files are redistributed.
- GPU/driver requirement checks shared by the installer preflight and *Help > Check System*
  (`mocap/gpu_support.py`, `tools/preflight.py`).
- `docs/DISTRIBUTION.md` and `docs/REAL_BOARD_CHECK.md`; USER_GUIDE updates.

## Support this fork

If this fork saves you time, you can support its development through
**[GitHub Sponsors](https://github.com/sponsors/mayalhc)**. Sponsorship supports maintenance of the
application code, tools and documentation in this repository. It does not sell, and does not grant
rights to, any third-party model, weight or body-model file, which remain under their providers' terms
(many are non-commercial research licenses).


[Object tracking and object FBX export](docs/USER_GUIDE.md#object-tracking)
are experimental. Tracking accuracy is limited, results can be unstable,
and these features may be removed in a future release.
The tracker struggles with objects that appear small or move quickly in the video.

## Sample videos

### Motion capture

https://github.com/user-attachments/assets/b948dd8c-43b9-493a-9d7f-2fae0317695e

[Download original sample](docs/samples/motion-capture.mp4)

### ViDiHand2 first-person motion capture

https://github.com/user-attachments/assets/df3928a9-fed5-4a81-9100-e1e31747a1a5

[Download original sample](docs/samples/vidihand2-first-person.mp4)

### Character retargeting

https://github.com/user-attachments/assets/1759f1bf-a0d0-409f-84d8-dde9409cfe6f

[Download original sample](docs/samples/character-retargeting.mp4)

### Multi Cam MoCap

https://github.com/user-attachments/assets/4c0b290b-4a65-4287-8d22-c63c96b3d080

[Download original sample](docs/samples/multi-cam-mocap.mp4)

### Streaming to Blender

https://github.com/user-attachments/assets/cc0e79bb-ecce-4752-ae14-3b6cea30c810

[Download original sample](docs/samples/streaming-to-blender.mp4)

### Unreal Engine MetaHuman live streaming

https://github.com/user-attachments/assets/3353f5ca-6393-40af-822f-210a77f51003

## Install and run

The steps below cover Windows. For the experimental x86-64 Linux AppImage and
source installation, follow the [Linux support branch guide](https://github.com/toyxyz/toyxyz_RGBMocap/blob/linux_support/docs/LINUX.md).
The AppImage was tested on WSL 2. For experimental Apple Silicon setup and
its supported workflows, follow the [macOS support branch guide](https://github.com/toyxyz/toyxyz_RGBMocap/blob/macos_support/docs/MACOS.md).

> [!IMPORTANT]
> On Windows 11, Smart App Control in **On** mode may block the unsigned private
> Python runtime used by RGB MoCap. This can stop installation or launch.
> See [Smart App Control troubleshooting](docs/USER_GUIDE.md#smart-app-control-on-windows-11).

1. Install [Git for Windows](https://git-scm.com/download/win). Choose the setup
   option that makes Git available to Command Prompt and third-party programs.
   Open a new **Command Prompt** and confirm `git --version` works. Clone into
   a short, writable folder such as `C:\RGBMoCap`.

   ```cmd
   git clone https://github.com/mayalhc/Chamiseul_RGBMocap.git C:\RGBMoCap
   cd /d C:\RGBMoCap
   ```

2. Prepare the runtimes for ExMR, FlowHMR and GVHMR with their supported add-ons,
   plus PEAR live-preview support,
   Blender, FFmpeg and native motion correction. AI weights and registered body
   files are downloaded separately in Model Manager:

   ```cmd
   install.cmd
   ```

3. Start the app:

   ```cmd
   RGBMoCap.exe
   ```

   Setup builds `RGBMoCap.exe`, a console-free launcher with the app icon, which you can pin to
   the taskbar. `RGBMoCap.cmd` starts the same app with a console; keep that console
   open while the app runs. Prepare the AI model files separately
   using **Model Manager**; some require account registration and manual download.

If setup fails with `WinError 3` or `WinError 206` and the error shows a long
path, see [Windows path length troubleshooting](docs/USER_GUIDE.md#windows-path-length-during-installation).

To update, close the app and run `update.cmd` from the same folder. See the
[installation guide](docs/USER_GUIDE.md#install) for disk space, prerequisites
and recovery.

Updates reuse recently verified, unchanged runtimes. If PEAR or camera-alignment
support preparation fails after the base installation succeeds, the base app
remains usable; rerun `install.cmd` to retry the unavailable support. See
[verification and repair](docs/USER_GUIDE.md#installation-verification-and-repair).

### Optional model runtimes

`install.cmd` prepares ExMR, FlowHMR, GVHMR and the small shared-runtime support
for [PEAR live preview](docs/models/PEAR.md). Install the following only if
you use them, after the base installation:

| Model | Separate setup command | Installation and usage |
| --- | --- | --- |
| MAMMA | `Setup_MAMMA.cmd` | [MAMMA guide](docs/MAMMA.md) |
| PromptHMR | `Setup_PromptHMR.cmd` | [PromptHMR guide](docs/models/PROMPTHMR.md) |
| FastCam for PromptHMR (optional) | `Setup_FastCam.cmd` or the option in PromptHMR setup | [FastCam setup and sample](docs/models/PROMPTHMR.md#optional-fastcam-world-correction) |
| GEM-X | `Setup_GEMX.cmd` | [GEM-X guide](docs/models/GEMX.md) |
| MoSE3 object tracking (experimental) | `Setup_MoSE3.cmd` (source only, reuses ExMR) | [Object Tracking setup](docs/USER_GUIDE.md#object-tracking) |
| ViDiHand2 (experimental) | `Setup_ViDiHand2.cmd` (requires Git, reuses FlowHMR) | [ViDiHand2 setup and troubleshooting](docs/FIRST_PERSON_ARMS.md#local-runtime-setup) |

MAMMA and PromptHMR require **Visual Studio 2022 C++ Build Tools**, the Windows SDK and
**CUDA Toolkit 12.8** for local native builds. Close the app and review the
provider terms before setup. Then reopen it and prepare the selected model's
files in **Model Manager**. Their optional runtimes do not require each other;
`install.cmd` and `update.cmd` do not install them.

GEM-X uses the existing ExMR Python base with its own pinned inference packages.
Run its separate setup after `install.cmd`, then prepare its public files in
**Model Manager**. It does not require the C++ build tools or CUDA Toolkit.

PEAR reuses the base shared runtime with a small support overlay prepared by
`install.cmd` and `update.cmd`. No separate setup or compiler is required.
Model files are prepared separately.

For optional text-prompt and click-guided **Find person** tracking on Windows,
run `Setup_SAM31.cmd` after the base setup. Then choose **SAM 3.1** next to
**Find person** and use **Auto Download** on its 1.75 GB checkpoint row in
**Model Manager**. SAM 3.1 uses more VRAM than **Default** tracking.
**Resource Mode > Automatic** can offload tracking state and masks to system
RAM when VRAM is tight and retry once after CUDA runs out of memory.
See the [SAM 3.1 tracker guide](docs/models/SAM31.md#vram-use).

**Track Face** adds CPU face tracking for saved video. The 3D viewport shows
facial landmarks on SMPL-X, SMPL-H and SOMA surfaces. **Sensitive Detection**,
**Jaw from Lips** and **Steady Blinks** help with difficult face footage.
**Set Neutral** calibrates the selected person from the current frame.
**Export Face** saves ARKit-style coefficients as TXT or Unreal Live Link
Face CSV. Compatible retargeted characters can also show expressions in the
viewport and include facial animation in FBX or PMX VMD.
See [Face capture](docs/USER_GUIDE.md#face-capture),
[character retargeting](docs/USER_GUIDE.md#character-retargeting) and
[face streaming](docs/UNREAL_LIVE_LINK.md#optional-metahuman-face-streaming).

### Install with an AI agent

After cloning, open this repository folder in a local coding agent such as Codex.
The [agent guide](docs/AGENT_GUIDE.md) covers setup, models, capture, retargeting,
projects and resources. For example, ask:

```text
Help me install and run RGB MoCap on this Windows PC.
Read AGENTS.md and docs/AGENT_GUIDE.md first. Check the GPU and free disk space,
run install.cmd, and launch RGBMoCap.cmd. Help me prepare the ExMR model files.
Preserve existing models, projects and settings, and keep the pinned runtimes.
Tell me when I need to sign in, accept provider terms or download a file manually.
```

For multi-camera capture, add:

```text
Also enable MAMMA. Follow docs/MAMMA_AGENT_SETUP.md to check the C++/CUDA tools,
run Setup_MAMMA.cmd after the required license review, and verify the native CUDA
modules. Help me prepare its models without changing the other model runtimes.
```

For PromptHMR instead, add:

```text
Also enable PromptHMR. Follow docs/models/PROMPTHMR.md and docs/AGENT_GUIDE.md.
Check the C++/CUDA tools, run Setup_PromptHMR.cmd after the required license
review, verify its CUDA checks, and help prepare the exact Model Manager files.
Keep other runtimes and existing projects unchanged.
```

MAMMA's [agent setup guide](docs/MAMMA_AGENT_SETUP.md) and the
[PromptHMR guide](docs/models/PROMPTHMR.md) include build checks and recovery.
Provider login and license acceptance remain your responsibility;
do not put passwords or account tokens in the agent chat.

For scripted reconstruction, export and streaming, see the [command-line guide](docs/CLI.md).

## Features

- Choose [Motion FPS](docs/USER_GUIDE.md#motion-fps) to use 30 fps by default or preserve source timing in ExMR, FlowHMR and PromptHMR.
- Optionally use RIFE frame interpolation for videos below 30 fps before offline
  reconstruction. The standard converter is the default. [RIFE setup and usage](docs/USER_GUIDE.md#rife-frame-interpolation)

- Manage model files across workflows in one window. See which workflows share each file, filter to dedicated models, and remove installed files after reviewing the affected workflows. [Model Manager guide](docs/USER_GUIDE.md#prepare-models)
- Reconstruct one or several people and preview the body mesh and animation bones.
- Edit foot, hand and body contact timing, including applying or clearing a whole track. The timeline shows enabled correction tracks. Stay in Place and Hand Floor Guard can each be limited to selected frames. See [Motion Correction](docs/USER_GUIDE.md#motion-correction).
- Reduce finger jitter in corrected ExMR, MAMMA and GVHMR with HandFlow using [Finger Smoothing](docs/USER_GUIDE.md#finger-smoothing).
- Retarget motion to Mixamo FBX, VRM and PMX humanoid characters. PMX VMD supports [experimental Foot IK and Center root motion](docs/USER_GUIDE.md#character-retargeting).
- Export source animation as FBX or BVH (Generic/Blender or 3ds Max Biped), with FBX A/T reference poses, an optional leading reference frame, per-person origin placement and symmetrical rest pose; export characters as FBX with or without meshes,
  or PMX character motion as VMD for MMD.
- Export portable Blender projects with source animation, video and saved cameras; MAMMA can include animated body meshes and every camera.
- Export animation for the stock UE5 Manny or Quinn skeleton. Include the bundled skinned mesh when the Unreal project has no mannequin assets. [UE5 mannequin FBX guide](docs/USER_GUIDE.md#ue5-mannequin-fbx)
- Export the current take, all takes for checked people, or individual takes. The export dialog shows what to do for each unavailable take. [Export guide](docs/USER_GUIDE.md#fbx-and-blender)
- Stream selected people's bones to Blender during playback or scrubbing, then bake their full recorded motion into Blender Actions. [Download the Blender add-on ZIP](blender_addon/rgbmocap_bone_stream.zip?raw=1) · [Installation and controls](docs/USER_GUIDE.md#stream-bones-to-blender)
- Stream motion to UE5 Manny, Quinn or MetaHuman through Unreal Live Link. RGB MoCap Connect can bake a paused take straight to an Unreal Animation Sequence and save a synchronized expression sequence for a Face-enabled MetaHuman. [Prebuilt Windows bundles](docs/UNREAL_LIVE_LINK.md#prebuilt-downloads) · [Bake and Sequencer setup](docs/UNREAL_LIVE_LINK.md#bake-a-connected-take)
- Preview and correct GEM-X's native SOMA motion, retarget to humanoid characters, and export the Native77 skeleton as FBX or BVH. The Blender bundle includes the evaluated surface and input video.
- Save side-by-side input video and the current 3D viewport as MP4 with **File > Export Preview...** (offline models).
- **Pixelate / Hide video** obscures on-screen previews and source thumbnails. Tracking, reconstruction and **Export Preview** use unobscured video. [Preview controls](docs/USER_GUIDE.md#people-preview-and-navigation)
- Inspect source-video/bone alignment in Camera Preview and display saved cameras in 3D, with optional background rotation refinement for FlowHMR/ExMR.
- Capture hands and camera-driven head motion from first-person video with ViDiHand2. Preview MANO hands, optionally fit arms with IK, and export the first-person skeleton as FBX. [ViDiHand2 guide](docs/FIRST_PERSON_ARMS.md)
- Save projects with separate results for each AI model.
- Reduce FlowHMR memory use with query-batched attention and optional sparse hand sampling; optional HaMeR refines fingers. See [controls and trade-offs](docs/models/FLOWHMR.md#controls) and [measured time/memory comparisons](docs/PERFORMANCE.md#flowhmr-query-batches-and-four-frame-hands-2026-11-03).
- Reduce camera-estimation VRAM with default-on **VGGT-Ω OPT** in FlowHMR with VGGT-Omega and in automatic MAMMA calibration. It also works in Low Memory mode. [Measured camera VRAM](docs/PERFORMANCE.md#vggt-camera-memory-with-opt)
- Track webcam or video input in real time with PEAR's experimental body/finger bone preview; tracking and poses may be unstable.

## How it works

1. Select an AI model and prepare its files in **Model Manager**, then use
   **File > Open Video...**, click the empty **Movie Clip** panel or drop a video
   onto the workspace. **File > Open Recent Projects** lists available saved projects.
   For MAMMA, select it before opening synchronized camera videos. Thumbnails
   switch the preview and one timeline trim applies to all views.
   Press `[` or `]` at the playhead to set the trim start or inclusive end.
   `Alt+[` and `Alt+]` reset each edge. [Timeline trimming](docs/USER_GUIDE.md#trim-the-clip-from-the-timeline)
2. For ExMR, FlowHMR or GVHMR, optionally use **Find person** to select people.
   Choose **Default** or use [SAM 3.1](docs/models/SAM31.md#track-people) for
   text prompts and click selection.
   PromptHMR tracks people together during reconstruction.
   MAMMA detects people during reconstruction; keep **VGGT-Omega + GeoCalib (Automatic)** and
   enter an approximate **Reference Height (m)**, or import camera calibration.
   Click **Reconstruct 3D**.
3. Review the motion. For models with Motion Correction, edit contacts if needed
   and click **Apply Correction**.
4. Use **File > Export...** to choose a format supported by the source model, or
   import a character, retarget the motion and export it.

In Blender 5.0 or later, use the [Toyxyz Blender Retargeter](https://github.com/toyxyz/toyxyz-blender-retargeter)
add-on to transfer exported RGB MoCap animation to another humanoid rig.

**PEAR · Live (Experimental)** tracks webcam or video input in real time. Tracking
and pose estimates may be unstable. Click **Start Live Tracking** to attempt camera
alignment and begin the bone preview. If alignment fails, tracking continues from
the selected camera with a warning; camera fusion and aligned foot lock are unavailable.
Recording, offline correction and export are unavailable in this live mode.
See the [PEAR guide](docs/models/PEAR.md) for its controls.

## FlowHMR motion for commercial projects

The [FlowHMR model card](https://huggingface.co/fafsaf1/flowhmr-0.46B#license)
allows commercial use of generated motion, including in games and animation.
It limits use of the pretrained weights to non-commercial educational, research
and nonprofit purposes. Check that your intended use of the weights is permitted
before running inference for paid production or a service.

For motion you plan to use commercially, select **FlowHMR** under **AI Motion Model**
and check **FlowHMR Settings** on the right before reconstruction.

| Setting | Moving camera or unsure | Fixed camera without zoom |
| --- | --- | --- |
| **Body Model** | **SOMA-X (Experimental)** | **SOMA-X (Experimental)** |
| **Camera / Sampling** | **Moving / Unknown - Auto** | **Static Camera** |
| **Camera Model** | **VGGT-1B-Commercial** | Disabled. Static skips VGGT. |
| **HaMeR Finger Refinement** | **Off** | **Off** |

These choices avoid the default SMPL-H body and VGGT-Omega camera models.
FlowHMR still produces finger motion with HaMeR off. Open **Model Manager** to
download **SOMA-X Neutral Shape** and **SOMA-X Template Rig**. For moving footage,
[request access from Meta](https://huggingface.co/facebook/VGGT-1B-Commercial),
then download and import `model.safetensors` on the VGGT-1B-Commercial row.

Click **Reconstruct 3D**, review the new result and use **File > Export...**.
Changing a selector or exporting an old take leaves its original dependencies
unchanged. Check the rights to your footage, characters and third-party assets.
See [FlowHMR setup and license scope](docs/models/FLOWHMR.md#commercial-motion-outputs).

## Supported AI models

In our subjective tests, **PromptHMR** could improve relative placement and
interactions between multiple people in a **single video**, but its overall
motion quality was lower than **ExMR**. It does not support finger tracking.

| Model / original project | Body representation | Fingers | Setup and use |
| --- | --- | --- | --- |
| [PEAR](https://github.com/Pixel-Talk/PEAR) · experimental live preview; may be unstable | SMPL-X / FLAME | Included | [PEAR guide](docs/models/PEAR.md) |
| [ExMR](https://github.com/twehrbein/ExMR) | SMPL-X | Included | [ExMR guide](docs/models/EXMR.md) |
| [FlowHMR](https://github.com/flowhmr/flowhmr) | SMPL-H (default) or SOMA-X (experimental) | Included | [FlowHMR guide](docs/models/FLOWHMR.md) |
| [GVHMR](https://github.com/zju3dv/GVHMR) | SMPL-X | Optional HandFlow add-on | [GVHMR guide](docs/models/GVHMR.md) |
| [MAMMA](https://mamma.is.tue.mpg.de/) · multi-view motion capture | SMPL-X | Included | [MAMMA guide](docs/MAMMA.md) |
| [PromptHMR](https://github.com/yufu-wang/PromptHMR) | SMPL-X | Not generated | [PromptHMR guide](docs/models/PROMPTHMR.md) |
| [GEM-X](https://github.com/NVlabs/GEM-X) · fast processing, relatively low motion quality in our tests | SOMA Native77 | Included | [GEM-X guide](docs/models/GEMX.md) |
| [ViDiHand2](https://github.com/NTUYWANG103/ViDiHand) · first-person capture | Hands and camera-driven head, optional arms | Included | [ViDiHand2 guide](docs/FIRST_PERSON_ARMS.md) |

Requires 64-bit Windows, a compatible NVIDIA GPU/driver and OpenGL 4.3.
Model files are acquired separately; some require registration and license acceptance.

**Installed models and runtimes:** approximately **77.8 GB (72.5 GiB)** for the
six full-body workflows, including supported add-ons, Blender and FFmpeg, when the GEM-X CUDA files can be shared. Based on the measured inventory, excluding
projects, caches or retained downloads; shared files are counted once.
ViDiHand2 reuses the installed FlowHMR runtime. Its source and checkpoints
are outside this inventory.

| Configuration | Runtime | Models | Total |
| --- | ---: | ---: | ---: |
| ExMR + FlowHMR + GVHMR and supported add-ons | 12.35 GiB | 28.89 GiB | 41.23 GiB |
| MAMMA additional files | 6.11 GiB | 3.53 GiB | 9.65 GiB |
| PromptHMR additional files, Fixed Camera | 6.22 GiB | 6.13 GiB | 12.34 GiB |
| GEM-X additional files, with CUDA sharing | 2.13 GiB | 7.11 GiB | 9.24 GiB |
| **Six full-body workflows** | **26.81 GiB** | **45.66 GiB** | **72.46 GiB** |
| PEAR live preview, additional | Small support overlay; shared runtime reused | ~2.84 GiB | ~2.85 GiB |

Including PEAR, the estimated combined model/runtime total is about
**75.31 GiB (80.9 GB)**, before the additional space listed below. If GEM-X
cannot share the verified CUDA DLLs, add about **2.95 GiB**. GeoCalib weights
(about **0.11 GiB**) are shared by MAMMA and PEAR and counted once; both also reuse VGGT. See the
[PEAR camera guide](docs/models/PEAR.md#multiple-fixed-cameras-and-camera-align).

Optional PromptHMR moving-camera support adds approximately **18.6 MiB** of
native modules and **1.55 GiB** of weights beyond these totals; see its model guide.

**MAMMA, PromptHMR and GEM-X require separate runtime installation.** Run
`Setup_MAMMA.cmd`, `Setup_PromptHMR.cmd` or `Setup_GEMX.cmd` after `install.cmd`, as described
[above](#optional-model-runtimes). They are not installed by `install.cmd` or
`update.cmd`; obtain weights separately in Model Manager.

App source, C++/CUDA compiler tools, installation temporary files and saved work
need additional space. These are measured sizes, not a setup free-space guarantee.
See [storage and installation details](docs/USER_GUIDE.md#installed-size).

[Cache and project cleanup: paths and deletion effects](docs/USER_GUIDE.md#storage-and-cleanup).

## Resources and speed

Start with **Resource Mode > Automatic**. It uses the fast supported path when
memory permits and falls back to a supported Low Memory path when needed.
Memory-saving methods depend on the model; **Low Memory** can trade slower
loading/transfers and more system RAM for lower VRAM use. See each model's guide
for implemented options and limits. **Resource Safety**, below Resource Mode,
defaults on. Turn it off to bypass low-RAM stopping and the VRAM allocator limit;
Automatic batching and actual allocation-error handling stay active. See the
[Resource Safety details](docs/PERFORMANCE.md#resource-safety).

Short paired tests reduced peak allocated VRAM from **5.68 to 3.87 GiB** for ExMR
and **6.10 to 2.77 GiB** for FlowHMR. Separate short-clip tests of connected
processing phases cut worker time by **44% for ExMR** and **24% for FlowHMR**,
with unchanged measured peak VRAM. These are different tests, not full-job
speed guarantees. See [resource modes, measured savings and acceleration](docs/PERFORMANCE.md)
for conditions, per-model results, direct-video preprocessing and output differences.

FlowHMR's **Adaptive Batching** selects 1–16 Fast SAM frames from available memory;
Low Memory uses one. Warm feature tests took 16–23% less time at batch 16 than at
batch 4, with peak allocated VRAM rising from 3.84 to 5.43 GiB. Whole-job gains can
be smaller. Batch selection and OOM retry messages appear in Console and CMD.

## Documentation

- [User guide: installation, controls and settings](docs/USER_GUIDE.md)
- [Model guides: files, defaults, options and limitations](docs/models/README.md)
- [Research papers and citations](docs/CITATIONS.md)
- [Recorded processing time, VRAM and RAM](docs/USER_GUIDE.md#recorded-processing-time-and-vram)
- [Resource modes and measured optimizations](docs/PERFORMANCE.md)
- [MAMMA: additional installation, model files and multi-video workflow](docs/MAMMA.md)
- [PromptHMR: additional installation, model files and camera workflows](docs/models/PROMPTHMR.md)
- [Development and builds](docs/BUILD.md)
- [Agent operating and development guide](docs/AGENT_GUIDE.md)
- [Source validation](docs/VALIDATION.md)
- [Third-party notices and model terms](THIRD_PARTY_NOTICES.md)

Original RGB MoCap code and documentation use the [MIT License](LICENSE).
Third-party components and model files retain their own licenses.
