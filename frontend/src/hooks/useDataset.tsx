import React, { createContext, useContext, useState } from "react";
import type { DatasetId } from "@/types";

interface DatasetContextValue {
  datasetId: DatasetId;
  setDatasetId: (id: DatasetId) => void;
  datasetLabel: string;
}

const DatasetContext = createContext<DatasetContextValue | undefined>(undefined);

const LABELS: Record<DatasetId, string> = {
  telecom: "Telecom Churn (OpenML 40701)",
  ibm_telco: "IBM Telco Churn",
};

export const DatasetProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [datasetId, setDatasetIdState] = useState<DatasetId>(() => {
    const saved = localStorage.getItem("ci_dataset_id");
    return saved === "ibm_telco" ? "ibm_telco" : "telecom";
  });

  const setDatasetId = (id: DatasetId) => {
    setDatasetIdState(id);
    localStorage.setItem("ci_dataset_id", id);
  };

  return (
    <DatasetContext.Provider value={{ datasetId, setDatasetId, datasetLabel: LABELS[datasetId] }}>
      {children}
    </DatasetContext.Provider>
  );
};

export function useDataset(): DatasetContextValue {
  const ctx = useContext(DatasetContext);
  if (!ctx) throw new Error("useDataset must be used inside DatasetProvider");
  return ctx;
}
