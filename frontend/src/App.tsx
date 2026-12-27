import { useCallback, useEffect, useRef, useState } from 'react'
import { Loader2 } from 'lucide-react'
import { apiClient, IS_MOCK_MODE } from './api/client'
import { MockBanner } from './components/Badges'
import { ErrorBox } from './components/ErrorBox'
import { ProgressOverlay } from './components/ProgressOverlay'
import { HEALTH_RETRY_INTERVAL_MS, WAKE_BANNER_DELAY_MS } from './lib/constants'
import { formatIndianInteger, parseBudgetInput } from './lib/format'
import {
  clearCampaignId,
  loadCampaignId,
  loadThemePreference,
  saveCampaignId,
  saveThemePreference,
  type ThemeMode,
} from './lib/storage'
import { ApproveBar } from './sections/ApproveBar'
import { BriefCard } from './sections/BriefCard'
import { ChatPanel } from './sections/ChatPanel'
import { Header } from './sections/Header'
import { PlanView } from './sections/PlanView'
import {
  ApiClientError,
  type CampaignPlan,
  type ChatMessage,
  type HealthResponse,
  type PlannedCreator,
  type RejectedCandidate,
} from './types/api'

function App() {
  // Theme (light default with dark-mode toggle persisted in localStorage)
  const [theme, setTheme] = useState<ThemeMode>(() => loadThemePreference())

  // Backend health + cold-start wake banner
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState(false)
  const [isWaking, setIsWaking] = useState(false)
  const healthTimerRef = useRef<number | null>(null)
  const wakeDelayRef = useRef<number | null>(null)

  // Session state
  const [campaignId, setCampaignId] = useState<string | null>(null)
  const [briefText, setBriefText] = useState('')
  const [budgetInput, setBudgetInput] = useState('')
  const [sessionNotice, setSessionNotice] = useState<string | null>(null)
  const [isRestoring, setIsRestoring] = useState(false)

  // Plan + session version history
  const [latestPlan, setLatestPlan] = useState<CampaignPlan | null>(null)
  const [viewedPlanId, setViewedPlanId] = useState<string | null>(null)
  const [versionHistory, setVersionHistory] = useState<CampaignPlan[]>([])
  const [isGenerating, setIsGenerating] = useState(false)
  const [planStartedAt, setPlanStartedAt] = useState<number>(0)
  const [planError, setPlanError] = useState<ApiClientError | null>(null)
  const [planUpdateNotice, setPlanUpdateNotice] = useState<string | null>(null)

  // Chat state
  const [chatHistory, setChatHistory] = useState<ChatMessage[]>([])
  const [messageLlmUsed, setMessageLlmUsed] = useState<Record<string, boolean>>({})
  const [chatDraft, setChatDraft] = useState('')
  const [isSendingChat, setIsSendingChat] = useState(false)
  const [chatError, setChatError] = useState<ApiClientError | null>(null)
  const [lastFailedChatMessage, setLastFailedChatMessage] = useState<string | null>(
    null,
  )

  // Creator selection (for "Remove <selected creator name>" quick chip)
  const [selectedCreatorId, setSelectedCreatorId] = useState<string | null>(null)

  // Approval state
  const [isApproving, setIsApproving] = useState(false)
  const [approveError, setApproveError] = useState<ApiClientError | null>(null)
  const [revertedFromApproved, setRevertedFromApproved] = useState(false)

  const viewedPlan =
    versionHistory.find((item) => item.plan_id === viewedPlanId) ?? latestPlan

  const activeSelectedCreator =
    viewedPlan?.selected_creators.find(
      (creator) => creator.creator_id === selectedCreatorId,
    ) ?? viewedPlan?.selected_creators[0] ?? null

  const firstRejectedCreator = viewedPlan?.rejected_candidates[0] ?? null

  // Sync Tailwind dark class on <html>
  useEffect(() => {
    const root = document.documentElement
    if (theme === 'dark') {
      root.classList.add('dark')
    } else {
      root.classList.remove('dark')
    }
    saveThemePreference(theme)
  }, [theme])

  const clearHealthTimers = useCallback(() => {
    if (healthTimerRef.current !== null) {
      window.clearTimeout(healthTimerRef.current)
      healthTimerRef.current = null
    }
    if (wakeDelayRef.current !== null) {
      window.clearTimeout(wakeDelayRef.current)
      wakeDelayRef.current = null
    }
  }, [])

  // Health polling with automatic wake-up message & retry
  const checkHealth = useCallback(async () => {
    clearHealthTimers()
    wakeDelayRef.current = window.setTimeout(() => {
      setIsWaking(true)
    }, WAKE_BANNER_DELAY_MS)

    try {
      const response = await apiClient.getHealth()
      clearHealthTimers()
      setHealth(response)
      setHealthError(false)
      setIsWaking(false)
      setBudgetInput((prev) =>
        prev.trim().length > 0
          ? prev
          : formatIndianInteger(response.planning_limits.default_budget_inr),
      )
    } catch {
      clearHealthTimers()
      setHealthError(true)
      setIsWaking(true)
      healthTimerRef.current = window.setTimeout(() => {
        void checkHealth()
      }, HEALTH_RETRY_INTERVAL_MS)
    }
  }, [clearHealthTimers])

  useEffect(() => {
    void checkHealth()
    return clearHealthTimers
  }, [checkHealth, clearHealthTimers])

  // Restore saved campaign from localStorage on mount
  useEffect(() => {
    const savedId = loadCampaignId()
    if (!savedId) return

    let cancelled = false
    setIsRestoring(true)

    apiClient
      .getResults(savedId)
      .then((results) => {
        if (cancelled) return
        setCampaignId(results.campaign_id)
        setBriefText(results.brief_text)
        setBudgetInput(formatIndianInteger(results.budget))
        setLatestPlan(results.plan)
        setViewedPlanId(results.plan.plan_id)
        setVersionHistory([results.plan])
        setChatHistory(results.chat_history)
        setSelectedCreatorId(results.plan.selected_creators[0]?.creator_id ?? null)
      })
      .catch((err: unknown) => {
        if (cancelled) return
        if (err instanceof ApiClientError && err.status === 404) {
          clearCampaignId()
          setSessionNotice(
            'Your previous campaign session was not found on the server (it may have restarted). Start fresh below.',
          )
        } else if (err instanceof ApiClientError) {
          setPlanError(err)
        }
      })
      .finally(() => {
        if (!cancelled) {
          setIsRestoring(false)
        }
      })

    return () => {
      cancelled = true
    }
  }, [])

  const upsertPlanVersion = (plan: CampaignPlan) => {
    setLatestPlan(plan)
    setViewedPlanId(plan.plan_id)
    setVersionHistory((prev) => {
      const exists = prev.some((item) => item.plan_id === plan.plan_id)
      if (exists) {
        return prev.map((item) => (item.plan_id === plan.plan_id ? plan : item))
      }
      return [...prev, plan].sort((a, b) => a.version - b.version)
    })
  }

  // Generate plan flow: POST /api/campaigns then POST /api/campaigns/{id}/plan
  const handleGeneratePlan = async () => {
    const cleanedBrief = briefText.trim()
    const parsedBudget = parseBudgetInput(budgetInput)
    if (cleanedBrief.length < 10 || parsedBudget === null) return

    setPlanError(null)
    setChatError(null)
    setApproveError(null)
    setSessionNotice(null)
    setPlanUpdateNotice(null)
    setRevertedFromApproved(false)
    setIsGenerating(true)
    setPlanStartedAt(Date.now())

    try {
      const campaign = await apiClient.createCampaign({
        brief_text: cleanedBrief,
        budget: parsedBudget,
      })
      setCampaignId(campaign.id)
      saveCampaignId(campaign.id)

      const plan = await apiClient.generatePlan(campaign.id)
      setVersionHistory([plan])
      setLatestPlan(plan)
      setViewedPlanId(plan.plan_id)
      setChatHistory([])
      setMessageLlmUsed({})
      setSelectedCreatorId(plan.selected_creators[0]?.creator_id ?? null)
    } catch (err: unknown) {
      if (err instanceof ApiClientError) {
        setPlanError(err)
      } else {
        setPlanError(
          new ApiClientError({
            status: 0,
            code: 'UNKNOWN_ERROR',
            message: 'Unable to generate the plan right now.',
          }),
        )
      }
    } finally {
      setIsGenerating(false)
    }
  }

  // Retry generating plan on the same campaign if creation succeeded, else full flow
  const handleRetryPlan = async () => {
    if (!campaignId) {
      await handleGeneratePlan()
      return
    }
    setPlanError(null)
    setIsGenerating(true)
    setPlanStartedAt(Date.now())
    try {
      const plan = await apiClient.generatePlan(campaignId)
      upsertPlanVersion(plan)
      setSelectedCreatorId(plan.selected_creators[0]?.creator_id ?? null)
    } catch (err: unknown) {
      if (err instanceof ApiClientError) {
        setPlanError(err)
      }
    } finally {
      setIsGenerating(false)
    }
  }

  // Send chat turn: POST /api/campaigns/{id}/chat
  const handleSendChat = async (message: string) => {
    if (!campaignId || isSendingChat) return

    const wasApprovedBefore = latestPlan?.status === 'approved'
    const previousVersion = latestPlan?.version ?? 0

    setChatError(null)
    setApproveError(null)
    setLastFailedChatMessage(null)
    setChatDraft('')
    setIsSendingChat(true)

    try {
      const response = await apiClient.sendChat(campaignId, { message })
      setChatHistory(response.chat_history)

      // Record llm_used from ChatResponse strictly for the new assistant message in this session
      if (response.llm_used !== undefined) {
        const lastAssistant = [...response.chat_history]
          .reverse()
          .find((item) => item.role === 'assistant')
        if (lastAssistant) {
          setMessageLlmUsed((prev) => ({
            ...prev,
            [lastAssistant.id]: response.llm_used === true,
          }))
        }
      }

      if (response.plan) {
        upsertPlanVersion(response.plan)
        if (response.plan.version > previousVersion) {
          setPlanUpdateNotice(`Plan updated to v${response.plan.version}`)
        }
        if (wasApprovedBefore && response.plan.status === 'draft') {
          setRevertedFromApproved(true)
        }
        setSelectedCreatorId((prevId) => {
          const stillExists = response.plan.selected_creators.some(
            (creator) => creator.creator_id === prevId,
          )
          return stillExists
            ? prevId
            : response.plan.selected_creators[0]?.creator_id ?? null
        })
      }
    } catch (err: unknown) {
      setLastFailedChatMessage(message)
      setChatDraft(message)
      if (err instanceof ApiClientError) {
        setChatError(err)
      } else {
        setChatError(
          new ApiClientError({
            status: 0,
            code: 'UNKNOWN_ERROR',
            message: 'Could not send your message. Please try again.',
          }),
        )
      }
    } finally {
      setIsSendingChat(false)
    }
  }

  // Approve plan: POST /api/campaigns/{id}/approve
  const handleApprove = async () => {
    if (!campaignId || isApproving) return
    setApproveError(null)
    setIsApproving(true)

    try {
      const response = await apiClient.approvePlan(campaignId)
      upsertPlanVersion(response.plan)
      setRevertedFromApproved(false)
      setPlanUpdateNotice(null)
    } catch (err: unknown) {
      if (err instanceof ApiClientError) {
        setApproveError(err)
      } else {
        setApproveError(
          new ApiClientError({
            status: 0,
            code: 'UNKNOWN_ERROR',
            message: 'Could not approve the plan right now.',
          }),
        )
      }
    } finally {
      setIsApproving(false)
    }
  }

  const handleReset = () => {
    clearCampaignId()
    setCampaignId(null)
    setLatestPlan(null)
    setViewedPlanId(null)
    setVersionHistory([])
    setChatHistory([])
    setMessageLlmUsed({})
    setChatDraft('')
    setPlanError(null)
    setChatError(null)
    setApproveError(null)
    setSessionNotice(null)
    setPlanUpdateNotice(null)
    setRevertedFromApproved(false)
    setSelectedCreatorId(null)
  }

  const handleSelectCreator = (creator: PlannedCreator) => {
    setSelectedCreatorId(creator.creator_id)
  }

  const handleAskWhyNot = (candidate: RejectedCandidate) => {
    void handleSendChat(`Why not ${candidate.name}?`)
  }

  const showGlobalMockBanner =
    IS_MOCK_MODE || Boolean(health?.is_mock_planner)

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      {showGlobalMockBanner && (
        <MockBanner
          reason={
            IS_MOCK_MODE
              ? 'Frontend is running in mock mode (VITE_USE_MOCK=true) using example JSON from docs/API_CONTRACT.md.'
              : 'Backend planner_mode is mock_stub (is_mock_planner=true).'
          }
        />
      )}

      <Header
        health={health}
        healthError={healthError}
        isWaking={isWaking}
        isMockModeEnv={IS_MOCK_MODE}
        theme={theme}
        onToggleTheme={() =>
          setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))
        }
        onRetryHealth={() => void checkHealth()}
      />

      {/* Cold-start waking banner */}
      {isWaking && !health && (
        <div
          role="status"
          className="border-b border-amber-200 bg-amber-50 px-4 py-2.5 text-center text-xs font-medium text-amber-900 dark:border-amber-500/30 dark:bg-amber-950/40 dark:text-amber-200 sm:text-sm"
        >
          <span className="inline-flex items-center gap-2">
            <Loader2 className="h-4 w-4 animate-spin" />
            Waking up the server, this can take up to a minute…
          </span>
        </div>
      )}

      <main className="mx-auto w-full max-w-[1400px] flex-1 space-y-6 px-4 py-6 sm:px-6 lg:px-8">
        {sessionNotice && (
          <div
            role="status"
            className="flex items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 text-sm text-slate-700 shadow-sm dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300"
          >
            <span>{sessionNotice}</span>
            <button
              type="button"
              onClick={() => setSessionNotice(null)}
              className="text-xs font-semibold text-indigo-600 hover:underline dark:text-indigo-400"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Brief card */}
        <BriefCard
          briefText={briefText}
          budgetInput={budgetInput}
          planningLimits={health?.planning_limits ?? null}
          isGenerating={isGenerating}
          hasExistingPlan={latestPlan !== null}
          onBriefChange={setBriefText}
          onBudgetChange={setBudgetInput}
          onSubmit={() => void handleGeneratePlan()}
          onReset={handleReset}
        />

        {/* Restoring session spinner */}
        {isRestoring && (
          <div className="flex items-center justify-center gap-2 rounded-2xl border border-slate-200 bg-white py-10 text-sm text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300">
            <Loader2 className="h-4 w-4 animate-spin text-indigo-600 dark:text-indigo-400" />
            Restoring your previous campaign session…
          </div>
        )}

        {/* Plan error */}
        {planError && (
          <ErrorBox
            error={planError}
            onRetry={() => void handleRetryPlan()}
            onDismiss={() => setPlanError(null)}
            retryLabel={planError.isTimeout ? 'Retry plan generation' : 'Retry'}
          />
        )}

        {/* Approve error */}
        {approveError && (
          <ErrorBox
            error={approveError}
            onRetry={() => void handleApprove()}
            onDismiss={() => setApproveError(null)}
            retryLabel="Retry approval"
          />
        )}

        {/* Plan progress screen during generation */}
        {isGenerating && <ProgressOverlay startedAt={planStartedAt} />}

        {/* Main workspace: Plan (centre) + Sticky Chat (right on desktop, bottom on mobile) */}
        {!isRestoring && viewedPlan && !isGenerating && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="min-w-0 lg:col-span-8">
              <PlanView
                plan={viewedPlan}
                latestPlanVersion={latestPlan?.version ?? viewedPlan.version}
                versionHistory={versionHistory}
                selectedCreatorId={activeSelectedCreator?.creator_id ?? null}
                isDark={theme === 'dark'}
                updateNotice={planUpdateNotice}
                onSelectVersion={(planId) => setViewedPlanId(planId)}
                onSelectCreator={handleSelectCreator}
                onAskWhyNot={handleAskWhyNot}
                onDismissNotice={() => setPlanUpdateNotice(null)}
              />
            </div>

            <div className="min-w-0 lg:col-span-4">
              <ChatPanel
                messages={chatHistory}
                messageLlmUsed={messageLlmUsed}
                draftInput={chatDraft}
                hasPlan={latestPlan !== null}
                isSending={isSendingChat}
                error={chatError}
                rejectedCreatorName={firstRejectedCreator?.name ?? null}
                selectedCreatorName={activeSelectedCreator?.name ?? null}
                onDraftChange={setChatDraft}
                onSend={(msg) => void handleSendChat(msg)}
                onRetry={() => {
                  if (lastFailedChatMessage) {
                    void handleSendChat(lastFailedChatMessage)
                  }
                }}
                onDismissError={() => setChatError(null)}
              />
            </div>
          </div>
        )}

        {/* Empty state before any plan is generated */}
        {!isRestoring && !viewedPlan && !isGenerating && !planError && (
          <section className="rounded-2xl border border-dashed border-slate-300 bg-white/60 px-6 py-12 text-center dark:border-slate-700 dark:bg-slate-900/50">
            <h2 className="text-base font-semibold text-slate-800 dark:text-slate-100">
              Your campaign plan will appear here
            </h2>
            <p className="mx-auto mt-1.5 max-w-md text-sm text-slate-500 dark:text-slate-400">
              Enter your brief above (or click <strong>Use sample brief</strong>)
              and click <strong>Generate plan</strong> to get a constraint-checked
              influencer spending recommendation.
            </p>
          </section>
        )}
      </main>

      <ApproveBar
        plan={latestPlan}
        revertedFromApproved={revertedFromApproved}
        isApproving={isApproving}
        isBusy={isGenerating || isSendingChat}
        onApprove={() => void handleApprove()}
      />
    </div>
  )
}

export default App
