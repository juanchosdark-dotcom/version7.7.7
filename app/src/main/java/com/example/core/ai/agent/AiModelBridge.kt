package com.example.core.ai.agent

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale
import java.util.UUID

enum class AgentToolName(
  val toolId: String,
  val displayName: String,
  val description: String,
) {
  ANALYZE_TIMELINE_AND_CLIPS(
    toolId = "analyze_timeline_and_clips",
    displayName = "Analizar timeline y clips",
    description = "Inspecciona duración, silencios, ritmo de audio, resolución y estado actual de pistas.",
  ),
  SMART_CUT_AND_TRIM(
    toolId = "smart_cut_and_trim",
    displayName = "Cortar silencios y ajustar ritmo",
    description = "Elimina silencios muertos, recorta clips, reordena segmentos y ajusta velocidad (0.25x-4.0x).",
  ),
  APPLY_VISUAL_LOOK_AND_FX(
    toolId = "apply_visual_look_and_fx",
    displayName = "Look visual, Shaders y Keyframes",
    description = "Aplica LUTs o archivos .cube, encadena shaders GL y programa keyframes CubicBezier.",
  ),
  INSERT_TRANSITION_BETWEEN_CLIPS(
    toolId = "insert_transition_between_clips",
    displayName = "Insertar transiciones entre cortes",
    description = "Coloca transiciones Crossfade, Slide, Zoom o Flash entre cortes de vídeo con crossfade de audio.",
  ),
  GENERATE_BILINGUAL_SUBTITLES(
    toolId = "generate_bilingual_subtitles",
    displayName = "Subtítulos bilingües ES -> EN",
    description = "Transcribe/traduce español a inglés, divide en bloques rítmicos cortos para Shorts/Reels y aplica estilo animado.",
  ),
  MIX_AND_MASTER_AUDIO(
    toolId = "mix_and_master_audio",
    displayName = "Mezcla y mastering de audio",
    description = "Ajusta volúmenes por pista, aplica fade-in/out y activa auto-ducking bajo la voz.",
  ),
  PREPARE_AND_TRIGGER_EXPORT(
    toolId = "prepare_and_trigger_export",
    displayName = "Preparar y lanzar exportación + SEO",
    description = "Configura preset (Social Optimizado o YouTube Master 60fps), genera JSON SEO en inglés y lanza exportación.",
  );

  companion object {
    fun fromToolId(id: String?): AgentToolName? =
      entries.firstOrNull { it.toolId.equals(id?.trim(), ignoreCase = true) }
  }
}

enum class LocalLlmBackendKind(val label: String) {
  EMBEDDED_HEURISTIC("Motor Agéntico Local (On-Device)"),
  OLLAMA_HTTP("Servidor Ollama (LAN / Local)"),
  LLAMA_CPP_HTTP("Servidor llama.cpp (OpenAI JSON)"),
}

data class LocalLlmEndpointConfig(
  val backendKind: LocalLlmBackendKind = LocalLlmBackendKind.EMBEDDED_HEURISTIC,
  val baseUrl: String = "http://127.0.0.1:11434",
  val modelName: String = "qwen2.5:7b-instruct",
  val timeoutMs: Int = 8_000,
  val fallbackToEmbeddedOnError: Boolean = true,
)

enum class AgentMacroPreset(
  val macroId: String,
  val title: String,
  val subtitle: String,
  val naturalPrompt: String,
) {
  AUTO_SHORT_VIRAL_ES_EN(
    macroId = "macro_auto_short_viral_es_en",
    title = "Auto-Short Viral es→en",
    subtitle = "Corta pausas · Zoom inicio · Subtítulos EN Pop · Social 1080×1920 60fps + SEO",
    naturalPrompt =
      "Corta las pausas largas, ponle un zoom suave al inicio con transición zoom entre clips, " +
        "traduce mis subtítulos al inglés con estilo llamativo para Shorts, mezcla audio con ducking " +
        "y déjalo listo para Social Optimizado 60fps",
  ),
  CLEAN_SILENCES_CINEMA_LOOK(
    macroId = "macro_clean_silences_cinema_look",
    title = "Limpiar silencios + Look Cine",
    subtitle = "Elimina pausas · Kodak 2383 + Curva S + Grano + Halation · Audio masterizado",
    naturalPrompt =
      "Analiza la línea, limpia los silencios muertos, aplica Look Cine Kodak 2383 con grano fino y halation, " +
        "agrega crossfade entre clips y masteriza el audio con fade-in/out",
  ),
  PREPARE_MASTER_4K_60FPS(
    macroId = "macro_prepare_master_4k_60fps",
    title = "Preparar Master 4K 60fps",
    subtitle = "Estudio nítido · Nitidez adaptativa · YouTube Master 4K 60fps HEVC + SEO JSON",
    naturalPrompt =
      "Aplica estudio nítido con sharpen, balancea audio y prepara exportación YouTube Master 4K 60fps HEVC con metadatos SEO en inglés",
  ),
}

data class ToolParameterSchema(
  val name: String,
  val type: String,
  val description: String,
  val required: Boolean = false,
  val enumValues: List<String> = emptyList(),
)

data class AgentToolDefinition(
  val tool: AgentToolName,
  val parameters: List<ToolParameterSchema>,
)

data class ToolCallInvocation(
  val callId: String = "call_${UUID.randomUUID().toString().take(8)}",
  val toolName: AgentToolName,
  val arguments: Map<String, Any?> = emptyMap(),
)

data class AgentPlanningRequest(
  val userPrompt: String,
  val projectName: String,
  val totalDurationMs: Long,
  val videoClipCount: Int,
  val audioClipCount: Int,
  val subtitleClipCount: Int,
  val hasExistingSubtitles: Boolean,
  val hardwareTierLabel: String,
  val triggerExportOnFinish: Boolean = true,
  val hasAudioTrack: Boolean = true,
)

data class AgentPlanResponse(
  val planId: String,
  val reasoningSummary: String,
  val toolCalls: List<ToolCallInvocation>,
  val backendUsed: LocalLlmBackendKind,
  val usedFallback: Boolean = false,
  val providerNote: String? = null,
)

/**
 * Bridge connecting the agentic orchestrator to either an embedded on-device semantic planner
 * or a local HTTP LLM server (Ollama / llama.cpp) using strict JSON tool calling schemas.
 */
interface AiModelBridge {
  suspend fun planToolCalls(
    request: AgentPlanningRequest,
    config: LocalLlmEndpointConfig = LocalLlmEndpointConfig(),
  ): Result<AgentPlanResponse>

  companion object {
    val TOOL_DEFINITIONS: List<AgentToolDefinition> =
      listOf(
        AgentToolDefinition(
          tool = AgentToolName.ANALYZE_TIMELINE_AND_CLIPS,
          parameters =
            listOf(
              ToolParameterSchema("includeSilenceScan", "boolean", "Scan audio gaps and dead silences", required = false),
              ToolParameterSchema("includeFxInventory", "boolean", "Inspect LUTs, GL shaders and keyframes", required = false),
            ),
        ),
        AgentToolDefinition(
          tool = AgentToolName.SMART_CUT_AND_TRIM,
          parameters =
            listOf(
              ToolParameterSchema("removeSilences", "boolean", "Remove silent segments"),
              ToolParameterSchema("maxClipDurationMs", "integer", "Trim/cap excessive tail duration"),
              ToolParameterSchema("speedMultiplier", "number", "Playback speed 0.25 to 4.0"),
              ToolParameterSchema("reorderHookFirst", "boolean", "Move punchiest segment first"),
            ),
        ),
        AgentToolDefinition(
          tool = AgentToolName.APPLY_VISUAL_LOOK_AND_FX,
          parameters =
            listOf(
              ToolParameterSchema("lookPreset", "string", "cinema | vibrant | studio | noir | clean"),
              ToolParameterSchema("lutPresetId", "string", "LUT ID or custom .cube ID"),
              ToolParameterSchema("addIntroZoom", "boolean", "Add smooth CubicBezier intro zoom"),
              ToolParameterSchema("addPanMotion", "boolean", "Add smooth pan keyframe"),
              ToolParameterSchema("rotationDegrees", "number", "Keyframe rotation delta"),
              ToolParameterSchema("enableVignette", "number", "0.0-1.0"),
              ToolParameterSchema("enableFilmGrain", "number", "0.0-1.0"),
              ToolParameterSchema("enableHighlightGlow", "number", "0.0-1.0"),
              ToolParameterSchema("enableSharpen", "number", "0.0-1.0"),
              ToolParameterSchema("cropLeft", "number", "Normalized crop left 0.0-0.9"),
              ToolParameterSchema("cropTop", "number", "Normalized crop top 0.0-0.9"),
              ToolParameterSchema("cropRight", "number", "Normalized crop right 0.1-1.0"),
              ToolParameterSchema("cropBottom", "number", "Normalized crop bottom 0.1-1.0"),
              ToolParameterSchema("targetWidth", "integer", "Target canvas width px"),
              ToolParameterSchema("targetHeight", "integer", "Target canvas height px"),
              ToolParameterSchema("reframeAspectLabel", "string", "Target aspect label e.g. 9:16 or 1100x1200"),
            ),
        ),
        AgentToolDefinition(
          tool = AgentToolName.INSERT_TRANSITION_BETWEEN_CLIPS,
          parameters =
            listOf(
              ToolParameterSchema(
                "transitionType",
                "string",
                "Transition style",
                enumValues = listOf("CROSS_DISSOLVE", "SLIDE_LEFT", "SLIDE_RIGHT", "ZOOM_IN", "FADE_WHITE", "FADE_BLACK"),
              ),
              ToolParameterSchema("durationMs", "integer", "Transition duration in ms (200..1500)"),
              ToolParameterSchema("splitIfSingleClip", "boolean", "Split single video clip at midpoint to enable transition"),
            ),
        ),
        AgentToolDefinition(
          tool = AgentToolName.GENERATE_BILINGUAL_SUBTITLES,
          parameters =
            listOf(
              ToolParameterSchema("sourceLanguage", "string", "es"),
              ToolParameterSchema("targetLanguage", "string", "en"),
              ToolParameterSchema("splitForShorts", "boolean", "Split into short rhythmic blocks"),
              ToolParameterSchema("boldViralStyle", "boolean", "Apply vibrant animated Pop style"),
            ),
        ),
        AgentToolDefinition(
          tool = AgentToolName.MIX_AND_MASTER_AUDIO,
          parameters =
            listOf(
              ToolParameterSchema("voiceVolume", "number", "Video/voice gain 0.0-2.0"),
              ToolParameterSchema("musicVolume", "number", "Background music gain 0.0-1.5"),
              ToolParameterSchema("fadeInMs", "integer", "Audio fade-in ms"),
              ToolParameterSchema("fadeOutMs", "integer", "Audio fade-out ms"),
              ToolParameterSchema("enableAutoDucking", "boolean", "Duck music under voice"),
            ),
        ),
        AgentToolDefinition(
          tool = AgentToolName.PREPARE_AND_TRIGGER_EXPORT,
          parameters =
            listOf(
              ToolParameterSchema(
                "preset",
                "string",
                "Export preset",
                enumValues = listOf("SOCIAL_OPTIMIZED_60FPS", "YOUTUBE_MASTER_1080P_HEVC", "YOUTUBE_MASTER_4K_HEVC"),
              ),
              ToolParameterSchema("fps", "integer", "24, 30, or 60"),
              ToolParameterSchema("generateSeoJson", "boolean", "Generate English SEO JSON metadata"),
              ToolParameterSchema("triggerExport", "boolean", "Enqueue render job immediately"),
              ToolParameterSchema("targetPlatform", "string", "Shorts / Reels / TikTok / YouTube"),
            ),
        ),
      )

    fun toolSchemasJson(): String {
      val toolsArr = JSONArray()
      for (def in TOOL_DEFINITIONS) {
        val propsObj = JSONObject()
        val reqArr = JSONArray()
        for (param in def.parameters) {
          val paramObj =
            JSONObject().apply {
              put("type", param.type)
              put("description", param.description)
              if (param.enumValues.isNotEmpty()) {
                put("enum", JSONArray(param.enumValues))
              }
            }
          propsObj.put(param.name, paramObj)
          if (param.required) reqArr.put(param.name)
        }
        val fnObj =
          JSONObject().apply {
            put("name", def.tool.toolId)
            put("description", def.tool.description)
            put(
              "parameters",
              JSONObject().apply {
                put("type", "object")
                put("properties", propsObj)
                put("required", reqArr)
              },
            )
          }
        toolsArr.put(
          JSONObject().apply {
            put("type", "function")
            put("function", fnObj)
          },
        )
      }
      return toolsArr.toString(2)
    }

    /**
     * Parses strict JSON tool calling payloads emitted by Ollama (`/api/chat`), llama.cpp
     * (`/v1/chat/completions`), or direct `{"reasoning":..., "tool_calls":[...]}` JSON blocks.
     */
    fun parseStrictToolCallsJson(
      rawJson: String,
      backendUsed: LocalLlmBackendKind,
    ): Result<AgentPlanResponse> =
      runCatching {
        val cleaned = extractJsonObjectOrArray(rawJson)
        val calls = mutableListOf<ToolCallInvocation>()
        var reasoning = "Plan JSON estructurado recibido"

        if (cleaned.startsWith("[")) {
          val arr = JSONArray(cleaned)
          for (i in 0 until arr.length()) {
            parseSingleCallObject(arr.getJSONObject(i))?.let { calls += it }
          }
        } else {
          val root = JSONObject(cleaned)
          reasoning =
            root.optString("reasoning")
              .ifBlank { root.optString("summary") }
              .ifBlank { reasoning }

          // Direct tool_calls array: {"tool_calls":[{"name":"...","arguments":{...}}]}
          if (root.has("tool_calls")) {
            val arr = root.getJSONArray("tool_calls")
            for (i in 0 until arr.length()) {
              parseSingleCallObject(arr.getJSONObject(i))?.let { calls += it }
            }
          } else if (root.has("message")) {
            // Ollama /api/chat shape
            val msg = root.getJSONObject("message")
            val msgCalls = msg.optJSONArray("tool_calls")
            if (msgCalls != null) {
              for (i in 0 until msgCalls.length()) {
                parseSingleCallObject(msgCalls.getJSONObject(i))?.let { calls += it }
              }
            } else if (msg.optString("content").isNotBlank()) {
              return parseStrictToolCallsJson(msg.getString("content"), backendUsed)
            }
          } else if (root.has("choices")) {
            // llama.cpp / OpenAI chat/completions shape
            val choices = root.getJSONArray("choices")
            if (choices.length() > 0) {
              val msg = choices.getJSONObject(0).getJSONObject("message")
              val msgCalls = msg.optJSONArray("tool_calls")
              if (msgCalls != null) {
                for (i in 0 until msgCalls.length()) {
                  parseSingleCallObject(msgCalls.getJSONObject(i))?.let { calls += it }
                }
              } else if (msg.optString("content").isNotBlank()) {
                return parseStrictToolCallsJson(msg.getString("content"), backendUsed)
              }
            }
          } else if (root.has("name") || root.has("tool")) {
            parseSingleCallObject(root)?.let { calls += it }
          }
        }

        require(calls.isNotEmpty()) {
          "La respuesta JSON del modelo no contiene tool_calls válidos"
        }

        AgentPlanResponse(
          planId = "plan_${UUID.randomUUID().toString().take(8)}",
          reasoningSummary = reasoning,
          toolCalls = calls,
          backendUsed = backendUsed,
        )
      }

    private fun parseSingleCallObject(obj: JSONObject): ToolCallInvocation? {
      val fnObj = obj.optJSONObject("function") ?: obj
      val rawName =
        fnObj.optString("name")
          .ifBlank { obj.optString("tool") }
          .ifBlank { obj.optString("tool_name") }
      val toolName = AgentToolName.fromToolId(rawName)
        ?: error("Herramienta no registrada en EditorToolRegistry: $rawName")

      val rawArgs = fnObj.opt("arguments") ?: obj.opt("args")
      val argsObj =
        when (rawArgs) {
          is JSONObject -> rawArgs
          is String -> if (rawArgs.isBlank()) JSONObject() else JSONObject(rawArgs)
          else -> JSONObject()
        }
      return ToolCallInvocation(
        callId = obj.optString("id").ifBlank { "call_${UUID.randomUUID().toString().take(8)}" },
        toolName = toolName,
        arguments = jsonObjectToMap(argsObj),
      )
    }

    private fun jsonObjectToMap(obj: JSONObject): Map<String, Any?> {
      val map = linkedMapOf<String, Any?>()
      val keys = obj.keys()
      while (keys.hasNext()) {
        val k = keys.next()
        val v: Any? = obj.opt(k)
        map[k] =
          when {
            v == null || v == JSONObject.NULL -> null
            v is JSONObject -> jsonObjectToMap(v)
            v is JSONArray -> (0 until v.length()).map { idx -> v.opt(idx) }
            else -> v
          }
      }
      return map
    }

    private fun extractJsonObjectOrArray(raw: String): String {
      val trimmed = raw.trim()
      val fencedMatch = Regex("```(?:json)?\\s*([\\s\\S]*?)```", RegexOption.IGNORE_CASE).find(trimmed)
      val candidate = fencedMatch?.groupValues?.getOrNull(1)?.trim() ?: trimmed
      val objStart = candidate.indexOf('{')
      val arrStart = candidate.indexOf('[')
      return when {
        arrStart in 0 until (if (objStart >= 0) objStart else Int.MAX_VALUE) -> {
          val end = candidate.lastIndexOf(']')
          if (end >= arrStart) candidate.substring(arrStart, end + 1) else candidate
        }
        objStart >= 0 -> {
          val end = candidate.lastIndexOf('}')
          if (end >= objStart) candidate.substring(objStart, end + 1) else candidate
        }
        else -> candidate
      }
    }
  }
}

/**
 * Deterministic on-device semantic planner translating Spanish or English natural language
 * directives into validated multi-step [ToolCallInvocation] pipelines.
 */
class EmbeddedLocalAgentBridge : AiModelBridge {
  override suspend fun planToolCalls(
    request: AgentPlanningRequest,
    config: LocalLlmEndpointConfig,
  ): Result<AgentPlanResponse> =
    runCatching {
      val prompt = request.userPrompt.trim()
      val lower = prompt.lowercase(Locale.ROOT)
      val calls = mutableListOf<ToolCallInvocation>()

      // Always inspect timeline first so downstream tools work on verified measurements.
      calls +=
        ToolCallInvocation(
          toolName = AgentToolName.ANALYZE_TIMELINE_AND_CLIPS,
          arguments = mapOf("includeSilenceScan" to true, "includeFxInventory" to true),
        )

      val wantsSilenceRemoval =
        lower.containsAny("pausa", "silenc", "limpia", "corta", "cut", "pause", "dead air", "short")
      val explicitSpeedMatch = Regex("""(\d+(?:\.\d+)?)\s*x""").find(lower)?.groupValues?.getOrNull(1)?.toFloatOrNull()
      val wantsSpeedUp = explicitSpeedMatch != null || lower.containsAny("dinámic", "dinamic", "rápid", "rapid", "fast")
      val wantsTrimForShort = lower.containsAny("short", "reel", "tiktok", "vertical")
      if (wantsSilenceRemoval || wantsSpeedUp || lower.containsAny("reordena", "reorder", "trim", "recorta")) {
        val args = linkedMapOf<String, Any?>(
          "removeSilences" to wantsSilenceRemoval,
          "reorderHookFirst" to lower.containsAny("reordena", "reorder", "hook", "gancho"),
        )
        if (explicitSpeedMatch != null) {
          args["speedMultiplier"] = explicitSpeedMatch.coerceIn(0.25f, 4.0f)
        } else if (lower.containsAny("cámara lenta", "slow motion", "lento")) {
          args["speedMultiplier"] = 0.65f
        }
        if (wantsTrimForShort && request.totalDurationMs > 58_000L) {
          args["maxClipDurationMs"] = 58_000L
        }
        calls += ToolCallInvocation(toolName = AgentToolName.SMART_CUT_AND_TRIM, arguments = args)
      }

      val wantsZoom = lower.containsAny("zoom", "acerca", "enfoque", "dinámic", "dinamic", "movimiento")
      val wantsPan = lower.containsAny("pan", "paneo", "desplaza")
      val wantsRotate = lower.containsAny("rota", "giro", "tilt")
      val wantsCinemaLook = lower.containsAny("cine", "kodak", "film", "película", "pelicula", "look")
      val wantsVibrant = lower.containsAny("vibran", "color", "llamativ", "short", "viral", "teal")
      val wantsStudio = lower.containsAny("estudio", "nítid", "nitid", "sharpen", "master", "4k", "rec709")
      val wantsGlitch = lower.containsAny("glitch", "cyber", "rgb")
      val wantsGrain = lower.containsAny("grano", "grain", "film")
      val wantsGlow = lower.containsAny("glow", "halation", "brillo")
      val wantsVignette = lower.containsAny("viñeta", "vineta", "vignette", "cine", "nocturn")
      val explicitResMatch = Regex("""(\d{3,4})\s*[x×]\s*(\d{3,4})""").findAll(lower).lastOrNull()
      val targetResW = explicitResMatch?.groupValues?.getOrNull(1)?.toIntOrNull()
      val targetResH = explicitResMatch?.groupValues?.getOrNull(2)?.toIntOrNull()
      val wantsReframe =
        lower.containsAny("reencuadr", "reframe", "encuadr", "crop") ||
          (targetResW != null && targetResH != null)
      if (wantsZoom || wantsPan || wantsRotate || wantsCinemaLook || wantsVibrant || wantsStudio ||
        wantsGlitch || wantsGrain || wantsGlow || wantsVignette || wantsReframe ||
        lower.containsAny("lut", "shader", "efecto", "keyframe")
      ) {
        val lookPreset =
          when {
            wantsGlitch -> "cyber"
            wantsCinemaLook -> "cinema"
            wantsStudio -> "studio"
            lower.containsAny("noir", "blanco y negro", "b&w") -> "noir"
            wantsVibrant -> "vibrant"
            else -> "studio"
          }
        val args = linkedMapOf<String, Any?>(
          "lookPreset" to lookPreset,
          "addIntroZoom" to wantsZoom,
          "addPanMotion" to wantsPan,
          "rotationDegrees" to if (wantsRotate) 3.5f else 0.0f,
          "enableVignette" to if (wantsVignette || wantsCinemaLook) 0.28f else 0.14f,
          "enableFilmGrain" to if (wantsGrain || wantsCinemaLook) 0.22f else 0f,
          "enableHighlightGlow" to if (wantsGlow || wantsCinemaLook) 0.30f else 0f,
          "enableSharpen" to if (wantsStudio || wantsZoom) 0.35f else 0.18f,
          "enableGlitch" to if (wantsGlitch) 0.38f else 0f,
        )
        if (targetResW != null && targetResH != null) {
          args["targetWidth"] = targetResW
          args["targetHeight"] = targetResH
          args["reframeAspectLabel"] = "${targetResW}x${targetResH}"
        } else if (wantsReframe && wantsTrimForShort) {
          args["targetWidth"] = 1080
          args["targetHeight"] = 1920
          args["reframeAspectLabel"] = "9:16"
        }
        calls += ToolCallInvocation(toolName = AgentToolName.APPLY_VISUAL_LOOK_AND_FX, arguments = args)
      }

      val wantsTransition =
        lower.containsAny("transic", "crossfade", "slide", "desliza", "flash", "dip", "corte") ||
          (wantsTrimForShort && request.videoClipCount >= 1)
      if (wantsTransition) {
        val transitionType =
          when {
            lower.containsAny("slide", "desliza") -> "SLIDE_LEFT"
            lower.containsAny("flash", "destello", "blanco") -> "FADE_WHITE"
            lower.containsAny("dip", "negro", "black") -> "FADE_BLACK"
            lower.containsAny("zoom") -> "ZOOM_IN"
            else -> "CROSS_DISSOLVE"
          }
        calls +=
          ToolCallInvocation(
            toolName = AgentToolName.INSERT_TRANSITION_BETWEEN_CLIPS,
            arguments =
              mapOf(
                "transitionType" to transitionType,
                "durationMs" to 450L,
                "splitIfSingleClip" to (request.videoClipCount == 1),
              ),
          )
      }

      val wantsSubtitles =
        lower.containsAny("subtít", "subtit", "traduc", "inglés", "ingles", "english", "caption", "viral")
      if (wantsSubtitles) {
        val boldStyle = lower.containsAny("llamativ", "pop", "viral", "short", "reel", "bold", "animad")
        calls +=
          ToolCallInvocation(
            toolName = AgentToolName.GENERATE_BILINGUAL_SUBTITLES,
            arguments =
              mapOf(
                "sourceLanguage" to "es",
                "targetLanguage" to "en",
                "splitForShorts" to (wantsTrimForShort || boldStyle || lower.containsAny("rítm", "ritm", "corto")),
                "boldViralStyle" to boldStyle,
              ),
          )
      }

      val wantsAudioMix =
        lower.containsAny("audio", "voz", "duck", "música", "musica", "volumen", "fade", "master", "short", "youtube")
      if (wantsAudioMix) {
        calls +=
          ToolCallInvocation(
            toolName = AgentToolName.MIX_AND_MASTER_AUDIO,
            arguments =
              mapOf(
                "voiceVolume" to 1.08f,
                "musicVolume" to 0.58f,
                "fadeInMs" to 250L,
                "fadeOutMs" to 500L,
                "enableAutoDucking" to true,
              ),
          )
      }

      val wantsYouTubeMaster4K =
        lower.containsAny("youtube master", "master 4k", "4k", "2160", "hevc", "h.265")
      val wantsYouTubeMaster1080 =
        lower.containsAny("youtube master 1080", "master 1080")
      val wantsExport =
        wantsYouTubeMaster4K ||
          wantsYouTubeMaster1080 ||
          lower.containsAny("export", "listo para", "short", "reel", "tiktok", "render", "seo", "youtube", "publica")
      if (wantsExport) {
        val presetName =
          when {
            wantsYouTubeMaster4K -> "YOUTUBE_MASTER_4K_HEVC"
            wantsYouTubeMaster1080 -> "YOUTUBE_MASTER_1080P_HEVC"
            else -> "SOCIAL_OPTIMIZED_60FPS"
          }
        val platform =
          when {
            lower.contains("tiktok") -> "TikTok"
            lower.contains("reel") -> "Instagram Reels"
            wantsYouTubeMaster4K || wantsYouTubeMaster1080 || lower.contains("youtube") ->
              if (lower.contains("short")) "YouTube Shorts" else "YouTube"
            else -> "YouTube Shorts / Reels / TikTok"
          }
        calls +=
          ToolCallInvocation(
            toolName = AgentToolName.PREPARE_AND_TRIGGER_EXPORT,
            arguments =
              mapOf(
                "preset" to presetName,
                "fps" to 60,
                "generateSeoJson" to true,
                "triggerExport" to request.triggerExportOnFinish,
                "targetPlatform" to platform,
              ),
          )
      }

      // If prompt was generic and produced only analyze, apply a balanced studio enhancement + audio check
      if (calls.size == 1) {
        calls +=
          ToolCallInvocation(
            toolName = AgentToolName.APPLY_VISUAL_LOOK_AND_FX,
            arguments =
              mapOf(
                "lookPreset" to "studio",
                "addIntroZoom" to true,
                "enableSharpen" to 0.25f,
              ),
          )
        if (request.hasAudioTrack) {
          calls +=
            ToolCallInvocation(
              toolName = AgentToolName.MIX_AND_MASTER_AUDIO,
              arguments =
                mapOf(
                  "voiceVolume" to 1.05f,
                  "musicVolume" to 0.62f,
                  "fadeInMs" to 200L,
                  "fadeOutMs" to 400L,
                  "enableAutoDucking" to true,
                ),
            )
        }
      }

      AgentPlanResponse(
        planId = "plan_${UUID.randomUUID().toString().take(8)}",
        reasoningSummary =
          "Plan agéntico de ${calls.size} pasos adaptado al perfil ${request.hardwareTierLabel} para \"$prompt\".",
        toolCalls = calls,
        backendUsed = LocalLlmBackendKind.EMBEDDED_HEURISTIC,
      )
    }

  private fun String.containsAny(vararg needles: String): Boolean =
    needles.any { this.contains(it) }
}

/**
 * Connects to a local HTTP LLM server (Ollama `/api/chat` or llama.cpp `/v1/chat/completions`)
 * with strict JSON Tool Calling schemas, optionally falling back to [EmbeddedLocalAgentBridge]
 * if the endpoint is offline.
 */
class LocalHttpLlmBridge(
  private val embeddedFallback: EmbeddedLocalAgentBridge = EmbeddedLocalAgentBridge(),
) : AiModelBridge {

  override suspend fun planToolCalls(
    request: AgentPlanningRequest,
    config: LocalLlmEndpointConfig,
  ): Result<AgentPlanResponse> {
    if (config.backendKind == LocalLlmBackendKind.EMBEDDED_HEURISTIC) {
      return embeddedFallback.planToolCalls(request, config)
    }

    val httpResult =
      withContext(Dispatchers.IO) {
        runCatching {
          val base = config.baseUrl.trim().trimEnd('/')
          val endpoint =
            when (config.backendKind) {
              LocalLlmBackendKind.OLLAMA_HTTP -> "$base/api/chat"
              LocalLlmBackendKind.LLAMA_CPP_HTTP -> "$base/v1/chat/completions"
              LocalLlmBackendKind.EMBEDDED_HEURISTIC -> base
            }
          val payloadJson = buildRequestPayload(request, config)
          val rawResponse = postJson(endpoint, payloadJson, config.timeoutMs)
          AiModelBridge.parseStrictToolCallsJson(rawResponse, config.backendKind).getOrThrow()
        }
      }

    return httpResult.recoverCatching { err ->
      if (!config.fallbackToEmbeddedOnError) {
        throw err
      }
      val fallbackPlan = embeddedFallback.planToolCalls(request, config).getOrThrow()
      fallbackPlan.copy(
        usedFallback = true,
        providerNote =
          "Servidor ${config.backendKind.label} no accesible; planificado al instante con agente on-device.",
      )
    }
  }

  private fun buildRequestPayload(
    request: AgentPlanningRequest,
    config: LocalLlmEndpointConfig,
  ): String {
    val systemPrompt =
      "You are FrameLine Studio Agent. Respond ONLY with strict JSON tool_calls using the provided functions. " +
        "Context: project='${request.projectName}', durationMs=${request.totalDurationMs}, " +
        "videoClips=${request.videoClipCount}, audioClips=${request.audioClipCount}, " +
        "hasAudioTrack=${request.hasAudioTrack}, " +
        "subtitles=${request.subtitleClipCount}, hardwareTier='${request.hardwareTierLabel}'."
    val messages =
      JSONArray()
        .put(JSONObject().put("role", "system").put("content", systemPrompt))
        .put(JSONObject().put("role", "user").put("content", request.userPrompt))
    val tools = JSONArray(AiModelBridge.toolSchemasJson())

    val root =
      JSONObject().apply {
        put("model", config.modelName)
        put("messages", messages)
        put("tools", tools)
        if (config.backendKind == LocalLlmBackendKind.OLLAMA_HTTP) {
          put("stream", false)
          put("format", "json")
        } else {
          put("temperature", 0.1)
          put("tool_choice", "auto")
        }
      }
    return root.toString()
  }

  private fun postJson(endpointUrl: String, body: String, timeoutMs: Int): String {
    val conn = (URL(endpointUrl).openConnection() as HttpURLConnection).apply {
      requestMethod = "POST"
      connectTimeout = timeoutMs.coerceIn(400, 2_000)
      readTimeout = timeoutMs.coerceIn(500, 30_000)
      doOutput = true
      setRequestProperty("Content-Type", "application/json; charset=utf-8")
      setRequestProperty("Accept", "application/json")
    }
    return try {
      OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { writer ->
        writer.write(body)
        writer.flush()
      }
      val status = conn.responseCode
      val stream = if (status in 200..299) conn.inputStream else conn.errorStream
      val text = stream?.bufferedReader(Charsets.UTF_8)?.use(BufferedReader::readText).orEmpty()
      if (status !in 200..299) {
        error("HTTP $status: ${text.take(180)}")
      }
      text
    } finally {
      conn.disconnect()
    }
  }
}
