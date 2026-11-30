package com.example.core.ai.agent

import com.example.core.export.SeoExportMetadata
import com.example.core.media.engine.PlannedMediaSource
import com.example.core.media.engine.TimelineRenderPlan
import com.example.core.media.engine.TimelineRenderPlanner
import com.example.core.media.model.ExportPreset
import com.example.core.media.model.RenderSettings
import com.example.core.media.probe.HardwareProfileReport
import com.example.core.model.AppliedAiAdjustment
import com.example.core.model.BuiltInSubtitleStyles
import com.example.core.model.CanvasSpec
import com.example.core.model.ClipKind
import com.example.core.model.ExportConfig
import com.example.core.model.LutPreset
import com.example.core.model.MediaAsset
import com.example.core.model.MediaFingerprint
import com.example.core.model.MediaType
import com.example.core.model.SilenceSegment
import com.example.core.model.SubtitleStylePreset
import com.example.core.model.TimelineState
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.io.File

/**
 * Digest of the most recent QualityGuard validation attached to [TimelineEditorState]
 * so tests and the editor UI can verify plan integrity without circular package coupling.
 */
data class ValidatedEditPlanDigest(
  val planId: String,
  val passed: Boolean,
  val violations: List<String> = emptyList(),
  val undoRedoCoherent: Boolean = true,
  val abCompareCoherent: Boolean = true,
  val validatedAtEpochMs: Long = System.currentTimeMillis(),
)

/**
 * Single observable source of truth shared between [FrameLineAiOrchestrator], [EditorToolRegistry],
 * `TimelineSkeletonViewModel`, and `EditorScreen`.
 */
data class TimelineEditorState(
  val projectName: String = "FrameLine Project",
  val timeline: TimelineState = TimelineState(),
  val assets: List<MediaAsset> = emptyList(),
  val selectedClipId: String? = null,
  val selectedMarkerId: String? = null,
  val appliedAiAdjustments: List<AppliedAiAdjustment> = emptyList(),
  val canvasSpec: CanvasSpec = CanvasSpec(),
  val selectedExportPreset: ExportPreset = ExportPreset.HD_1080P_H264,
  val customExportConfig: ExportConfig = ExportPreset.HD_1080P_H264.config,
  val renderSettings: RenderSettings = RenderSettings(),
  val savedSubtitleStyles: List<SubtitleStylePreset> = BuiltInSubtitleStyles.ALL,
  val savedLutPresets: List<LutPreset> = emptyList(),
  val detectedSilences: List<SilenceSegment> = emptyList(),
  val lastSeoMetadata: SeoExportMetadata? = null,
  val viewerAbBypassHeld: Boolean = false,
  val canUndo: Boolean = false,
  val canRedo: Boolean = false,
  val stateRevision: Long = 0L,
  val latestRenderPlan: TimelineRenderPlan? = null,
  val validatedEditPlan: ValidatedEditPlanDigest? = null,
)

/**
 * Atomic, thread-safe store holding the single shared [StateFlow<TimelineEditorState>].
 * Every structural mutation increments [TimelineEditorState.stateRevision] and rebuilds
 * [TimelineEditorState.latestRenderPlan] so `EditorScreen` immediately reflects AI & manual edits.
 */
class TimelineEditorStateStore(
  initialState: TimelineEditorState = TimelineEditorState(),
  private val projectRootDir: File = File("."),
  private val maxHistorySteps: Int = 20,
) {
  private val historyLock = Any()
  private val undoStack = ArrayDeque<TimelineEditorState>()
  private val redoStack = ArrayDeque<TimelineEditorState>()

  private val _state = MutableStateFlow(
    initialState.let { s ->
      if (s.latestRenderPlan == null && s.timeline.clips.isNotEmpty()) {
        s.copy(latestRenderPlan = buildRenderPlanFor(s, projectRootDir))
      } else {
        s
      }
    },
  )

  val state: StateFlow<TimelineEditorState> = _state.asStateFlow()

  val current: TimelineEditorState
    get() = _state.value

  val canUndo: Boolean
    get() = synchronized(historyLock) { undoStack.isNotEmpty() }

  val canRedo: Boolean
    get() = synchronized(historyLock) { redoStack.isNotEmpty() }

  fun commit(
    bumpRevision: Boolean = true,
    rebuildRenderPlan: Boolean = bumpRevision,
    recordUndoStep: Boolean = false,
    rootDir: File = projectRootDir,
    transform: (TimelineEditorState) -> TimelineEditorState,
  ): TimelineEditorState {
    var result: TimelineEditorState = _state.value
    _state.update { prev ->
      val transformed = transform(prev)
      val historyFlags =
        if (recordUndoStep) {
          synchronized(historyLock) {
            if (undoStack.size >= maxHistorySteps.coerceAtLeast(1)) {
              undoStack.removeFirst()
            }
            undoStack.addLast(prev)
            redoStack.clear()
            true to false
          }
        } else {
          transformed.canUndo to transformed.canRedo
        }
      val nextRevision = if (bumpRevision) prev.stateRevision + 1L else prev.stateRevision
      val withRevision =
        transformed.copy(
          stateRevision = nextRevision,
          canUndo = historyFlags.first,
          canRedo = historyFlags.second,
        )
      val nextPlan =
        if (rebuildRenderPlan) {
          buildRenderPlanFor(withRevision, rootDir)
        } else {
          withRevision.latestRenderPlan
        }
      result = withRevision.copy(latestRenderPlan = nextPlan)
      result
    }
    return result
  }

  fun undo(rootDir: File = projectRootDir): Boolean {
    var didUndo = false
    _state.update { prev ->
      val restored =
        synchronized(historyLock) {
          val previous = undoStack.removeLastOrNull() ?: return@synchronized null
          if (redoStack.size >= maxHistorySteps.coerceAtLeast(1)) {
            redoStack.removeFirst()
          }
          redoStack.addLast(prev)
          previous to (undoStack.isNotEmpty() to redoStack.isNotEmpty())
        } ?: return@update prev
      didUndo = true
      val (targetState, flags) = restored
      val bumped =
        targetState.copy(
          stateRevision = prev.stateRevision + 1L,
          canUndo = flags.first,
          canRedo = flags.second,
        )
      bumped.copy(latestRenderPlan = buildRenderPlanFor(bumped, rootDir))
    }
    return didUndo
  }

  fun redo(rootDir: File = projectRootDir): Boolean {
    var didRedo = false
    _state.update { prev ->
      val restored =
        synchronized(historyLock) {
          val next = redoStack.removeLastOrNull() ?: return@synchronized null
          if (undoStack.size >= maxHistorySteps.coerceAtLeast(1)) {
            undoStack.removeFirst()
          }
          undoStack.addLast(prev)
          next to (undoStack.isNotEmpty() to redoStack.isNotEmpty())
        } ?: return@update prev
      didRedo = true
      val (targetState, flags) = restored
      val bumped =
        targetState.copy(
          stateRevision = prev.stateRevision + 1L,
          canUndo = flags.first,
          canRedo = flags.second,
        )
      bumped.copy(latestRenderPlan = buildRenderPlanFor(bumped, rootDir))
    }
    return didRedo
  }

  fun rebuildRenderPlan(rootDir: File = projectRootDir): TimelineRenderPlan {
    val snap = _state.value
    val plan = buildRenderPlanFor(snap, rootDir)
    _state.update { it.copy(latestRenderPlan = plan) }
    return plan
  }

  fun toWorkingState(
    projectName: String = _state.value.projectName,
    hardwareProfile: HardwareProfileReport = HardwareProfileReport(),
    rootDir: File = projectRootDir,
    transcriptHint: String? = null,
  ): AgentWorkingState {
    val s = _state.value
    return AgentWorkingState(
      projectName = projectName,
      timeline = s.timeline,
      assets = s.assets,
      selectedClipId = s.selectedClipId,
      selectedExportPreset = s.selectedExportPreset,
      customExportConfig = s.customExportConfig,
      savedSubtitleStyles = s.savedSubtitleStyles,
      savedLutPresets = s.savedLutPresets,
      detectedSilences = s.detectedSilences,
      hardwareProfile = hardwareProfile,
      projectRootDir = rootDir,
      transcriptHint = transcriptHint,
      seoMetadata = s.lastSeoMetadata,
      canvasSpec = s.canvasSpec,
    )
  }

  fun applyWorkingState(
    working: AgentWorkingState,
    addedAdjustments: List<AppliedAiAdjustment> = emptyList(),
    replaceAdjustments: Boolean = false,
    bumpRevision: Boolean = true,
    recordUndoStep: Boolean = false,
    rootDir: File = working.projectRootDir,
    validatedPlanDigest: ValidatedEditPlanDigest? = null,
  ): TimelineEditorState =
    commit(
      bumpRevision = bumpRevision,
      rebuildRenderPlan = true,
      recordUndoStep = recordUndoStep,
      rootDir = rootDir,
    ) { prev ->
      val nextAdjustments =
        if (replaceAdjustments) {
          addedAdjustments
        } else {
          val existingIds = prev.appliedAiAdjustments.mapTo(mutableSetOf()) { it.adjustmentId }
          prev.appliedAiAdjustments + addedAdjustments.filterNot { it.adjustmentId in existingIds }
        }
      prev.copy(
        projectName = working.projectName,
        timeline = working.timeline,
        assets = working.assets,
        selectedClipId = working.selectedClipId ?: prev.selectedClipId,
        appliedAiAdjustments = nextAdjustments,
        canvasSpec = working.canvasSpec,
        selectedExportPreset = working.selectedExportPreset,
        customExportConfig = working.customExportConfig,
        savedSubtitleStyles = working.savedSubtitleStyles,
        savedLutPresets = working.savedLutPresets,
        detectedSilences = working.detectedSilences,
        lastSeoMetadata = working.seoMetadata ?: prev.lastSeoMetadata,
        validatedEditPlan = validatedPlanDigest ?: prev.validatedEditPlan,
      )
    }

  companion object {
    fun buildRenderPlanFor(
      editorState: TimelineEditorState,
      rootDir: File = File("."),
    ): TimelineRenderPlan {
      val knownAssets = editorState.assets.associateBy { it.assetId }
      val syntheticAssets =
        editorState.timeline.clips
          .mapNotNull { clip ->
            val assetId = clip.assetId ?: return@mapNotNull null
            if (assetId in knownAssets) return@mapNotNull null
            val mediaType =
              when (clip.kind) {
                ClipKind.AUDIO -> MediaType.AUDIO
                else -> MediaType.VIDEO
              }
            MediaAsset(
              assetId = assetId,
              type = mediaType,
              displayName = clip.label,
              relativePath = "media/$assetId.mp4",
              fingerprint =
                MediaFingerprint(
                  byteSize = 1_024L,
                  durationMs = maxOf(clip.sourceOutMs, clip.durationMs, 1_000L),
                  partialSha256 = "virtual_$assetId",
                  mimeType = if (mediaType == MediaType.AUDIO) "audio/mp4" else "video/mp4",
                  width = editorState.canvasSpec.width,
                  height = editorState.canvasSpec.height,
                  fps = editorState.canvasSpec.fps.toFloat(),
                  hasAudio = true,
                ),
            )
          }
          .distinctBy { it.assetId }
      val effectiveAssets = editorState.assets + syntheticAssets
      val useProxies = editorState.renderSettings.useProxiesForPreview
      return TimelineRenderPlanner.buildPlan(
        timeline = editorState.timeline,
        assets = effectiveAssets,
        sourceResolver = { asset ->
          TimelineRenderPlanner.resolveMediaSource(asset, rootDir, useProxies)
            ?: PlannedMediaSource(externalUri = "memory://${asset.assetId}")
        },
        customLutPresets = editorState.savedLutPresets,
      )
    }
  }
}
