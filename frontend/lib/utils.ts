import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/**
 * Safely format dataset values for display in violation cards, tables, and reports.
 * Handles boolean (True/False matching CSV and Python), numeric, string, null, and undefined.
 */
export function formatDatasetValue(val: any): string {
  if (val === null || val === undefined) {
    return "null";
  }
  if (typeof val === "boolean") {
    return val ? "True" : "False";
  }
  if (typeof val === "number") {
    if (Number.isNaN(val)) return "NaN";
    return String(val);
  }
  if (typeof val === "string") {
    const trimmed = val.trim();
    if (trimmed === "") return '""';
    if (trimmed.toLowerCase() === "true") return "True";
    if (trimmed.toLowerCase() === "false") return "False";
    return val;
  }
  if (typeof val === "object") {
    try {
      return JSON.stringify(val);
    } catch {
      return String(val);
    }
  }
  return String(val);
}
