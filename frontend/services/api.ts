import { PolicyUploadResponse, PolicyProcessResponse, PolicyAnalyzeRequest, PolicyAnalyzeResponse } from "@/types";

const BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api/v1";

function formatApiError(errorData: any, fallback: string): string {
  if (!errorData) return fallback;
  const detail = errorData.detail ?? errorData.error ?? errorData.message;
  if (!detail) return fallback;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((d: any) => d.msg || d.message || JSON.stringify(d)).join("; ");
  }
  if (typeof detail === "object") {
    return detail.msg || detail.message || detail.error || JSON.stringify(detail);
  }
  return String(detail);
}

export interface MappingResult {
  rule_field: string;
  mapped_column: string;
  confidence: number;
  match_type: string;
  debug?: Record<string, any>;
}

export interface ComplianceSummary {
  total_rows: number;
  violations: number;
  compliance_rate: number;
  flagged_records?: number;
  total_violation_instances?: number;
  unable_to_assess?: number;
  unable_to_assess_records?: number;
  compliant_rows?: number;
  compliant_records?: number;
  ground_truth?: {
    total_laundering_records: number;
    laundering_rate: number;
    laundering_caught_by_policy: number;
    laundering_evaded_policy: number;
    clean_records_flagged: number;
    clean_records_compliant: number;
  };
  all_flagged_records?: number;
}

export interface ComplianceReportPayload {
  summary: ComplianceSummary;
  violations: Array<{
    violation_id: string;
    rule: string;
    row_index: number;
    column: string;
    value: any;
    expected: string;
    message: string;
    severity: string;
    explanation?: string;
  }>;
  metrics: {
    high: number;
    medium: number;
    low: number;
  };
  chart_data: {
    labels: string[];
    values: number[];
  };
}

export interface DatasetInfo {
  dataset_id: string;
  columns: string[];
  rows: Record<string, any>[];
  total_rows: number;
  file_name: string;
  file_size: number;
  raw_csv: string;
}

export interface PipelineRunResponse {
  policy_pdf_path: string;
  dataset_csv_path: string;
  policy_type?: string;
  extracted_text_length: number;
  clause_count: number;
  clauses: string[];
  extracted_rules: any[];
  executable_rules: string[];
  rule_fields?: string[];
  all_rule_fields?: string[];
  schema_mappings: MappingResult[];
  compliance_metrics: ComplianceSummary;
  violations: any[];
  severity_counts: { high: number; medium: number; low: number };
  explanations: string[];
  final_report: ComplianceReportPayload;
  dataset?: DatasetInfo;
}

export interface PolicyExtractionResponse {
  clauses: string[];
  clause_count?: number;
  extracted_rules: any[];
  executable_rules: string[];
  rule_fields: string[];
  all_rule_fields?: string[];
  unsupported_clauses?: any[];
}

export const api = {
  uploadPolicy: async (file: File): Promise<PolicyUploadResponse> => {
    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch(`${BASE_URL}/policy/upload`, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(formatApiError(errorData, "Failed to upload policy"));
    }

    return response.json();
  },

  processPolicy: async (fileId: string): Promise<PolicyProcessResponse> => {
    const response = await fetch(`${BASE_URL}/policy/process/${fileId}`, {
      method: "POST",
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(formatApiError(errorData, "Failed to process policy"));
    }

    return response.json();
  },

  extractClausesDirect: async (file: File): Promise<{ clauses: string[]; policy_id: string }> => {
    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch(`${BASE_URL}/policy/extract`, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(formatApiError(errorData, "Failed to extract clauses from policy PDF"));
    }

    return response.json();
  },

  mapSchema: async (ruleFields: string[], datasetColumns: string[], datasetId?: string): Promise<MappingResult[]> => {
    const payload = {
      rules: ruleFields.map((field) => ({ field })),
      dataset: {
        dataset_id: datasetId || "default",
        columns: datasetColumns,
      },
    };

    const response = await fetch(`${BASE_URL}/schema/map`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(formatApiError(errorData, "Failed to execute schema mapping"));
    }

    return response.json();
  },

  checkCompliance: async (
    dataset: { dataset_id: string; columns: string[]; rows: any[] },
    rules: string[],
    mappings: MappingResult[]
  ): Promise<{ summary: ComplianceSummary; rule_results: any[] }> => {
    const payload = {
      dataset,
      rules,
      mappings,
    };

    const response = await fetch(`${BASE_URL}/compliance/check`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(formatApiError(errorData, "Failed to run compliance check"));
    }

    return response.json();
  },

  generateReport: async (executionOutput: any): Promise<ComplianceReportPayload> => {
    const response = await fetch(`${BASE_URL}/report/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(executionOutput),
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(formatApiError(errorData, "Failed to generate compliance report"));
    }

    return response.json();
  },

  extractPolicy: async (policyPdf: File): Promise<PolicyExtractionResponse> => {
    const formData = new FormData();
    formData.append("policy_pdf", policyPdf);

    const response = await fetch(`${BASE_URL}/compliance/extract-policy`, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(formatApiError(errorData, "Failed to extract policy rules"));
    }

    return response.json();
  },

  runCompliancePipeline: async (policyPdf?: File, datasetCsv?: File): Promise<PipelineRunResponse> => {
    const formData = new FormData();
    if (policyPdf) {
      formData.append("policy_pdf", policyPdf);
    }
    if (datasetCsv) {
      formData.append("dataset_csv", datasetCsv);
    }

    const response = await fetch(`${BASE_URL}/compliance/run-pipeline`, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(formatApiError(errorData, "Failed to run compliance pipeline"));
    }

    return response.json();
  },

  getDemoReport: async (): Promise<PipelineRunResponse> => {
    const response = await fetch(`${BASE_URL}/compliance/demo-report`, {
      method: "GET",
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(formatApiError(errorData, "Failed to fetch demo report"));
    }

    return response.json();
  },

  getDemoDataset: async (): Promise<DatasetInfo> => {
    const response = await fetch(`${BASE_URL}/dataset/demo`, {
      method: "GET",
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(formatApiError(errorData, "Failed to fetch demo dataset"));
    }

    return response.json();
  },

  uploadDataset: async (file: File): Promise<{ dataset_id: string; columns: string[]; rows: any[]; metadata: any }> => {
    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch(`${BASE_URL}/dataset/upload`, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(formatApiError(errorData, "Failed to upload dataset"));
    }

    return response.json();
  },

  analyzePolicy: async (body: PolicyAnalyzeRequest): Promise<PolicyAnalyzeResponse> => {
    const response = await fetch(`${BASE_URL}/policy/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(formatApiError(errorData, "Policy analysis failed"));
    }
    return response.json();
  },
};
