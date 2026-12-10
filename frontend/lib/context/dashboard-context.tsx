"use client";

import React, { createContext, useContext, useState, useEffect, useCallback, useMemo } from "react";
import { api, MappingResult, ComplianceReportPayload, PipelineRunResponse, PolicyExtractionResponse, DatasetInfo } from "@/services/api";

export interface PolicyState {
  file: File | null;
  fileName: string | null;
  clauses: string[];
  rules: any[];
  fileId: string | null;
  loading: boolean;
  error: string | null;
}

export interface DatasetState {
  file: File | null;
  fileName: string | null;
  columns: string[];
  rows: Record<string, any>[];
  msg: string | null;
  loading: boolean;
  error: string | null;
}

export interface MappingState {
  mappings: MappingResult[];
  loading: boolean;
  error: string | null;
}

export interface ReportState {
  data: ComplianceReportPayload | null;
  loading: boolean;
  error: string | null;
}

export interface DashboardSteps {
  policy: boolean;
  dataset: boolean;
  mapping: boolean;
  report: boolean;
}

export interface DashboardContextValue {
  policyState: PolicyState;
  datasetState: DatasetState;
  mappingState: MappingState;
  reportState: ReportState;
  steps: DashboardSteps;
  ruleFields: string[];
  handlePolicyChange: (e: React.ChangeEvent<HTMLInputElement>) => void;
  handleExtractPolicy: () => Promise<void>;
  handleDatasetChange: (e: React.ChangeEvent<HTMLInputElement>) => void;
  handleRunMapping: () => Promise<void>;
  handleGenerateReport: () => Promise<void>;
  loadDemoData: () => Promise<void>;
  loadDemoDataset: () => Promise<void>;
  resetPipeline: () => void;
}

const DashboardContext = createContext<DashboardContextValue | undefined>(undefined);

const DEFAULT_DEMO_RULE_FIELDS = ["amount", "status"];
const STORAGE_KEY = "dpc_dashboard_session_v3";

export function DashboardProvider({ children }: { children: React.ReactNode }) {
  const [policyState, setPolicyState] = useState<PolicyState>({
    file: null,
    fileName: null,
    clauses: [],
    rules: [],
    fileId: null,
    loading: false,
    error: null,
  });

  const [datasetState, setDatasetState] = useState<DatasetState>({
    file: null,
    fileName: null,
    columns: [],
    rows: [],
    msg: null,
    loading: false,
    error: null,
  });

  const [mappingState, setMappingState] = useState<MappingState>({
    mappings: [],
    loading: false,
    error: null,
  });

  const [reportState, setReportState] = useState<ReportState>({
    data: null,
    loading: false,
    error: null,
  });

  const [ruleFields, setRuleFields] = useState<string[]>(DEFAULT_DEMO_RULE_FIELDS);

  // Track progress steps
  const steps = useMemo<DashboardSteps>(() => ({
    policy: policyState.clauses.length > 0,
    dataset: datasetState.columns.length > 0,
    mapping: mappingState.mappings.length > 0,
    report: reportState.data !== null,
  }), [policyState.clauses, datasetState.columns, mappingState.mappings, reportState.data]);

  // Session storage hydration on mount (restores state on page refresh)
  useEffect(() => {
    if (typeof window === "undefined") return;
    try {
      const raw = sessionStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);

      if (parsed.policy && parsed.policy.clauses && parsed.policy.clauses.length > 0) {
        setPolicyState((prev) => ({
          ...prev,
          fileName: parsed.policy.fileName,
          clauses: parsed.policy.clauses,
          rules: parsed.policy.rules || [],
          fileId: parsed.policy.fileId,
          file: prev.file || null,
        }));
      }

      if (parsed.dataset && parsed.dataset.columns && parsed.dataset.columns.length > 0) {
        const rows = parsed.dataset.rows || [];
        const columns = parsed.dataset.columns || [];
        const fileName = parsed.dataset.fileName || "demo_transactions.csv";
        const rawCsv = parsed.dataset.rawCsv || (
          columns.length > 0 && rows.length > 0
            ? [columns.join(","), ...rows.map((r: any) => columns.map((c: any) => r[c] ?? "").join(","))].join("\n")
            : ""
        );
        const file = new File([rawCsv], fileName, { type: "text/csv" });

        setDatasetState((prev) => ({
          ...prev,
          file: prev.file || file,
          fileName,
          columns,
          rows,
          msg: parsed.dataset.msg || `Loaded dataset (${rows.length} rows, ${columns.length} columns).`,
        }));
      }

      if (parsed.mappings && parsed.mappings.length > 0) {
        setMappingState({
          mappings: parsed.mappings,
          loading: false,
          error: null,
        });
      }

      if (parsed.report) {
        setReportState({
          data: parsed.report,
          loading: false,
          error: null,
        });
      }

      if (parsed.ruleFields && parsed.ruleFields.length > 0) {
        setRuleFields(parsed.ruleFields);
      }
    } catch {
      // ignore parse / access errors
    }
  }, []);

  // Synchronize ruleFields with active policy rules so AML rules replace demo rules
  useEffect(() => {
    if (policyState.rules && policyState.rules.length > 0) {
      const fieldsSet = new Set<string>();
      policyState.rules.forEach((r: any) => {
        ["field", "target_field", "condition_field", "condition_target_field"].forEach((k) => {
          const v = r[k];
          // Exclude evaluation-only ground truth oracle
          if (v && typeof v === "string" && v !== "is_laundering") {
            fieldsSet.add(v);
          }
        });
      });
      const derived = Array.from(fieldsSet);
      if (derived.length > 0) {
        setRuleFields(derived);
      }
    } else if (policyState.clauses && policyState.clauses.length >= 70) {
      // Detected AML policy (74 clauses)
      setRuleFields(["amount", "sender_account", "receiver_account", "payment_format", "payment_currency", "received_currency", "time"]);
    }
  }, [policyState.rules, policyState.clauses]);

  // Sync state to sessionStorage whenever it changes
  useEffect(() => {
    if (typeof window === "undefined") return;
    try {
      if (policyState.clauses.length > 0 || datasetState.columns.length > 0) {
        const stateToPersist = {
          policy: {
            fileName: policyState.fileName,
            clauses: policyState.clauses,
            rules: policyState.rules,
            fileId: policyState.fileId,
          },
          dataset: {
            fileName: datasetState.fileName,
            columns: datasetState.columns,
            rows: datasetState.rows,
            msg: datasetState.msg,
          },
          mappings: mappingState.mappings,
          report: reportState.data,
          ruleFields,
        };
        sessionStorage.setItem(STORAGE_KEY, JSON.stringify(stateToPersist));
      }
    } catch {
      // ignore quota / private browsing errors
    }
  }, [policyState, datasetState, mappingState, reportState, ruleFields]);

  // Reset entire workflow state
  const resetPipeline = useCallback(() => {
    if (typeof window !== "undefined") {
      try {
        sessionStorage.removeItem(STORAGE_KEY);
      } catch {
        // ignore
      }
    }
    setPolicyState({
      file: null,
      fileName: null,
      clauses: [],
      rules: [],
      fileId: null,
      loading: false,
      error: null,
    });
    setDatasetState({
      file: null,
      fileName: null,
      columns: [],
      rows: [],
      msg: null,
      loading: false,
      error: null,
    });
    setMappingState({
      mappings: [],
      loading: false,
      error: null,
    });
    setReportState({
      data: null,
      loading: false,
      error: null,
    });
    setRuleFields(DEFAULT_DEMO_RULE_FIELDS);
  }, []);

  // 1. Policy selection handler
  const handlePolicyChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setPolicyState({
      file,
      fileName: file.name,
      clauses: [],
      rules: [],
      fileId: null,
      loading: false,
      error: null,
    });

    // Fix 3: Invalidate previous mappings, reports, and rule fields when policy changes
    setMappingState({
      mappings: [],
      loading: false,
      error: null,
    });
    setReportState({
      data: null,
      loading: false,
      error: null,
    });
    setRuleFields(DEFAULT_DEMO_RULE_FIELDS);
  }, []);

  // 2. Policy extraction handler (connects to backend PDF extraction + clause segmenter)
  const handleExtractPolicy = useCallback(async () => {
    if (!policyState.file) {
      setPolicyState((prev) => ({
        ...prev,
        error: "Policy PDF binary is missing. If you refreshed the page, please re-upload your policy document.",
      }));
      return;
    }

    setPolicyState((prev) => ({ ...prev, loading: true, error: null }));
    // Fix 3: Invalidate downstream mappings and reports when re-extracting policy
    setMappingState({
      mappings: [],
      loading: false,
      error: null,
    });
    setReportState({
      data: null,
      loading: false,
      error: null,
    });

    try {
      const res = await api.extractPolicy(policyState.file);
      setPolicyState((prev) => ({
        ...prev,
        clauses: res.clauses,
        rules: res.extracted_rules,
        loading: false,
        error: null,
      }));

      // Extract unique operational rule fields (excluding is_laundering ground truth oracle)
      let fields: string[] = [];
      if (res.rule_fields && Array.isArray(res.rule_fields) && res.rule_fields.length > 0) {
        fields = res.rule_fields.filter((f: string) => f !== "is_laundering");
      } else if (res.extracted_rules && Array.isArray(res.extracted_rules)) {
        const fieldsSet = new Set<string>();
        res.extracted_rules.forEach((r: any) => {
          ["field", "target_field", "condition_field", "condition_target_field"].forEach((k) => {
            const v = r[k];
            if (v && typeof v === "string" && v !== "is_laundering") {
              fieldsSet.add(v);
            }
          });
        });
        fields = Array.from(fieldsSet);
      }

      if (fields.length > 0) {
        setRuleFields(fields);
      }
    } catch (err: any) {
      setPolicyState((prev) => ({
        ...prev,
        loading: false,
        error: typeof err?.message === "string" ? err.message : JSON.stringify(err),
      }));
    }
  }, [policyState.file]);

  // 3. Dataset selection handler (parses CSV file in-browser for instant preview)
  const handleDatasetChange = useCallback(async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    // Fix 3: Invalidate previous mappings and reports when a new dataset is selected
    setMappingState({
      mappings: [],
      loading: false,
      error: null,
    });
    setReportState({
      data: null,
      loading: false,
      error: null,
    });

    setDatasetState((prev) => ({ ...prev, file, fileName: file.name, loading: true, error: null }));
    try {
      const text = await file.text();
      const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
      if (lines.length === 0) {
        throw new Error("CSV file is empty.");
      }

      const columns = lines[0].split(",").map((c) => c.trim().replace(/^["']|["']$/g, ""));
      const rows = lines.slice(1).map((line) => {
        const vals = line.split(",").map((v) => v.trim().replace(/^["']|["']$/g, ""));
        const rowObj: Record<string, any> = {};
        columns.forEach((col, idx) => {
          rowObj[col] = vals[idx] !== undefined ? vals[idx] : null;
        });
        return rowObj;
      });

      setDatasetState({
        file,
        fileName: file.name,
        columns,
        rows,
        msg: `Successfully parsed ${rows.length} records and ${columns.length} columns.`,
        loading: false,
        error: null,
      });
    } catch (err: any) {
      setDatasetState((prev) => ({
        ...prev,
        loading: false,
        error: typeof err?.message === "string" ? err.message : "Failed to parse CSV dataset.",
      }));
    }
  }, []);

  // 4. Schema mapping handler (executes production Random Forest + exact matcher)
  const handleRunMapping = useCallback(async () => {
    if (datasetState.columns.length === 0) return;

    // Fix 3: Invalidate stale compliance reports when recomputing mappings
    setReportState({
      data: null,
      loading: false,
      error: null,
    });

    setMappingState((prev) => ({ ...prev, loading: true, error: null }));
    try {
      const mappings = await api.mapSchema(ruleFields, datasetState.columns);
      setMappingState({
        mappings,
        loading: false,
        error: null,
      });
    } catch (err: any) {
      setMappingState((prev) => ({
        ...prev,
        loading: false,
        error: typeof err?.message === "string" ? err.message : "Failed to execute schema mapping.",
      }));
    }
  }, [ruleFields, datasetState.columns]);

  // 5. Compliance report generation handler (executes full compliance pipeline)
  const handleGenerateReport = useCallback(async () => {
    if (!policyState.file) {
      if (policyState.fileId === "e4a3aec1-9576-4ae2-ae55-82910a4f6cbd") {
        setReportState((prev) => ({ ...prev, loading: true, error: null }));
        try {
          const demoRes = await api.getDemoReport();
          setReportState({
            data: demoRes.final_report,
            loading: false,
            error: null,
          });
          return;
        } catch (err: any) {
          setReportState((prev) => ({
            ...prev,
            loading: false,
            error: typeof err?.message === "string" ? err.message : "Failed to generate demo compliance report.",
          }));
          return;
        }
      }
      setReportState((prev) => ({
        ...prev,
        loading: false,
        error: "Policy PDF binary is missing. Please re-select the policy PDF document to generate the compliance report.",
      }));
      return;
    }
    if (!datasetState.file) {
      setReportState((prev) => ({
        ...prev,
        loading: false,
        error: "Dataset CSV file is missing. Please select a valid dataset CSV file.",
      }));
      return;
    }

    setReportState((prev) => ({ ...prev, loading: true, error: null }));
    try {
      // Execute the unified backend compliance pipeline
      const pipelineRes = await api.runCompliancePipeline(
        policyState.file,
        datasetState.file
      );

      setReportState({
        data: pipelineRes.final_report,
        loading: false,
        error: null,
      });

      // Update mapping state if not already set
      if (mappingState.mappings.length === 0 && pipelineRes.schema_mappings) {
        setMappingState({
          mappings: pipelineRes.schema_mappings,
          loading: false,
          error: null,
        });
      }

      // If dataset state is missing rows or columns, update it from the pipeline response
      if (pipelineRes.dataset && pipelineRes.dataset.rows && pipelineRes.dataset.rows.length > 0) {
        const ds = pipelineRes.dataset;
        const rawCsv = ds.raw_csv || "";
        const fileName = ds.file_name || datasetState.fileName || "demo_transactions.csv";
        const file = new File([rawCsv], fileName, { type: "text/csv" });
        setDatasetState((prev) => ({
          ...prev,
          file: prev.file || file,
          fileName,
          columns: ds.columns,
          rows: ds.rows,
          msg: `Successfully evaluated ${ds.rows.length} records and ${ds.columns.length} columns.`,
        }));
      }
    } catch (err: any) {
      setReportState((prev) => ({
        ...prev,
        loading: false,
        error: typeof err?.message === "string" ? err.message : "Failed to generate compliance report.",
      }));
    }
  }, [policyState.file, policyState.fileId, datasetState.file, datasetState.fileName, mappingState.mappings]);

  // 6. One-click demo loader (loads verified demo artifacts, dataset, and report)
  const loadDemoData = useCallback(async () => {
    setReportState((prev) => ({ ...prev, loading: true, error: null }));
    try {
      const res = await api.getDemoReport();

      setPolicyState({
        file: null,
        fileName: "e4a3aec1-9576-4ae2-ae55-82910a4f6cbd.pdf",
        clauses: res.clauses,
        rules: res.extracted_rules,
        fileId: "e4a3aec1-9576-4ae2-ae55-82910a4f6cbd",
        loading: false,
        error: null,
      });

      // Dynamically load dataset records from pipeline response or dedicated demo dataset endpoint
      let datasetInfo: DatasetInfo | undefined = res.dataset;
      if (!datasetInfo || !datasetInfo.rows || datasetInfo.rows.length === 0) {
        try {
          datasetInfo = await api.getDemoDataset();
        } catch {
          // ignore fallback error
        }
      }

      const rawCsv = datasetInfo?.raw_csv || "";
      const fileName = datasetInfo?.file_name || "demo_transactions.csv";
      const columns = datasetInfo?.columns || [];
      const rows = datasetInfo?.rows || [];
      const demoFile = new File([rawCsv], fileName, { type: "text/csv" });

      setDatasetState({
        file: demoFile,
        fileName: fileName,
        columns: columns,
        rows: rows,
        msg: `Loaded demo transaction dataset (${rows.length} rows, ${columns.length} columns).`,
        loading: false,
        error: null,
      });

      setMappingState({
        mappings: res.schema_mappings,
        loading: false,
        error: null,
      });

      setReportState({
        data: res.final_report,
        loading: false,
        error: null,
      });

      setRuleFields(DEFAULT_DEMO_RULE_FIELDS);
    } catch (err: any) {
      setReportState((prev) => ({
        ...prev,
        loading: false,
        error: typeof err?.message === "string" ? err.message : "Failed to load demo compliance artifacts.",
      }));
    }
  }, []);

  // 7. Dedicated demo dataset loader for Dataset Validation page
  const loadDemoDataset = useCallback(async () => {
    setDatasetState((prev) => ({ ...prev, loading: true, error: null }));
    try {
      let ds: DatasetInfo | undefined;
      try {
        const res = await api.getDemoReport();
        ds = res.dataset;
        if (res.clauses && res.clauses.length > 0) {
          setPolicyState((prev) => ({
            ...prev,
            file: prev.file || null,
            fileName: prev.fileName || "e4a3aec1-9576-4ae2-ae55-82910a4f6cbd.pdf",
            clauses: res.clauses,
            rules: res.extracted_rules,
            fileId: prev.fileId || "e4a3aec1-9576-4ae2-ae55-82910a4f6cbd",
          }));
        }
        if (res.schema_mappings) {
          setMappingState((prev) => ({
            ...prev,
            mappings: res.schema_mappings,
          }));
        }
      } catch {
        // Fallback to standalone demo dataset endpoint
      }

      if (!ds || !ds.rows || ds.rows.length === 0) {
        ds = await api.getDemoDataset();
      }

      const rawCsv = ds?.raw_csv || "";
      const fileName = ds?.file_name || "demo_transactions.csv";
      const columns = ds?.columns || [];
      const rows = ds?.rows || [];
      const demoFile = new File([rawCsv], fileName, { type: "text/csv" });

      setDatasetState({
        file: demoFile,
        fileName: fileName,
        columns: columns,
        rows: rows,
        msg: `Loaded demo transaction dataset (${rows.length} rows, ${columns.length} columns).`,
        loading: false,
        error: null,
      });
    } catch (err: any) {
      setDatasetState((prev) => ({
        ...prev,
        loading: false,
        error: typeof err?.message === "string" ? err.message : "Failed to load demo dataset.",
      }));
    }
  }, []);

  const value = useMemo<DashboardContextValue>(
    () => ({
      policyState,
      datasetState,
      mappingState,
      reportState,
      steps,
      ruleFields,
      handlePolicyChange,
      handleExtractPolicy,
      handleDatasetChange,
      handleRunMapping,
      handleGenerateReport,
      loadDemoData,
      loadDemoDataset,
      resetPipeline,
    }),
    [
      policyState,
      datasetState,
      mappingState,
      reportState,
      steps,
      ruleFields,
      handlePolicyChange,
      handleExtractPolicy,
      handleDatasetChange,
      handleRunMapping,
      handleGenerateReport,
      loadDemoData,
      loadDemoDataset,
      resetPipeline,
    ]
  );

  return <DashboardContext.Provider value={value}>{children}</DashboardContext.Provider>;
}

export function useDashboard(): DashboardContextValue {
  const context = useContext(DashboardContext);
  if (!context) {
    throw new Error("useDashboard must be used within a DashboardProvider");
  }
  return context;
}
