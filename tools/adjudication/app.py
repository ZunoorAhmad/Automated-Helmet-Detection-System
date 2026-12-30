"""Tkinter GUI for local duplicate annotation adjudication."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import ImageTk

from .loader import load_groups
from .models import DuplicateGroup, VALID_DECISIONS
from .renderer import render_source
from .storage import DecisionStore, DecisionValidationError


FILTERS = (
    "All",
    "Unreviewed",
    "Reviewed",
    "Class Conflict",
    "Cross-Split",
    "Mixed",
    "Different Object Selection",
    "Same Object Different Box",
)


class AdjudicationApp(tk.Tk):
    def __init__(self, project_root: Path) -> None:
        super().__init__()
        self.project_root = project_root.resolve()
        self.groups = load_groups(project_root=self.project_root)
        self.store = DecisionStore(
            self.project_root / "docs" / "dataset" / "adjudication" / "adjudication_decisions.json"
        )
        self.store.load()
        self.filtered_indices: list[int] = []
        self.current_pos = 0
        self.unsaved = False
        self.photo_refs: list[ImageTk.PhotoImage] = []

        self.title("Helmet Dataset Annotation Adjudication")
        self.geometry("1360x900")
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self._build_ui()
        self.apply_filter(start_first_unreviewed=True)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        side = ttk.Frame(self, padding=8)
        side.grid(row=0, column=0, sticky="ns")
        main = ttk.Frame(self, padding=8)
        main.grid(row=0, column=1, sticky="nsew")
        main.rowconfigure(1, weight=1)
        main.columnconfigure(0, weight=1)

        self.info_text = tk.StringVar()
        ttk.Label(side, textvariable=self.info_text, justify="left", wraplength=310).pack(anchor="w", pady=(0, 8))

        ttk.Label(side, text="Filter").pack(anchor="w")
        self.filter_var = tk.StringVar(value="All")
        filter_box = ttk.Combobox(side, values=FILTERS, textvariable=self.filter_var, state="readonly", width=30)
        filter_box.pack(anchor="w", pady=(0, 8))
        filter_box.bind("<<ComboboxSelected>>", lambda _event: self.apply_filter())

        ttk.Label(side, text="Decision").pack(anchor="w")
        self.decision_var = tk.StringVar(value="MANUAL_RESOLUTION")
        for decision in VALID_DECISIONS:
            ttk.Radiobutton(side, text=decision, variable=self.decision_var, value=decision, command=self._mark_unsaved).pack(anchor="w")

        ttk.Separator(side).pack(fill="x", pady=8)
        ttk.Label(side, text="Canonical Source").pack(anchor="w")
        self.canonical_var = tk.StringVar()
        self.canonical_frame = ttk.Frame(side)
        self.canonical_frame.pack(anchor="w", fill="x", pady=(0, 8))

        ttk.Label(side, text="Merge Sources").pack(anchor="w")
        self.merge_frame = ttk.Frame(side)
        self.merge_frame.pack(anchor="w", fill="x", pady=(0, 8))
        self.merge_vars: dict[str, tk.BooleanVar] = {}

        ttk.Label(side, text="Reason / Notes").pack(anchor="w")
        self.reason = tk.Text(side, width=42, height=10, wrap="word")
        self.reason.pack(anchor="w", pady=(0, 8))
        self.reason.bind("<<Modified>>", self._on_reason_modified)

        button_row = ttk.Frame(side)
        button_row.pack(fill="x", pady=4)
        ttk.Button(button_row, text="Previous", command=self.previous_group).pack(side="left", padx=(0, 4))
        ttk.Button(button_row, text="Next", command=self.next_group).pack(side="left", padx=(0, 4))
        ttk.Button(button_row, text="Save", command=self.save_current).pack(side="left", padx=(0, 4))
        ttk.Button(button_row, text="Save & Next", command=self.save_and_next).pack(side="left")

        jump_row = ttk.Frame(side)
        jump_row.pack(fill="x", pady=4)
        ttk.Label(jump_row, text="Jump").pack(side="left")
        self.jump_var = tk.StringVar()
        ttk.Entry(jump_row, textvariable=self.jump_var, width=8).pack(side="left", padx=4)
        ttk.Button(jump_row, text="Go", command=self.jump_to_group).pack(side="left")

        ttk.Button(side, text="Export Summary", command=self.export_summary).pack(anchor="w", pady=(8, 2))
        self.status_text = tk.StringVar()
        ttk.Label(side, textvariable=self.status_text, justify="left", wraplength=310).pack(anchor="w", pady=(8, 0))

        self.warning_label = ttk.Label(main, text="", foreground="red", font=("Segoe UI", 14, "bold"))
        self.warning_label.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self.canvas = tk.Canvas(main, background="white")
        self.canvas.grid(row=1, column=0, sticky="nsew")
        yscroll = ttk.Scrollbar(main, orient="vertical", command=self.canvas.yview)
        yscroll.grid(row=1, column=1, sticky="ns")
        self.canvas.configure(yscrollcommand=yscroll.set)
        self.image_frame = ttk.Frame(self.canvas)
        self.canvas_window = self.canvas.create_window((0, 0), window=self.image_frame, anchor="nw")
        self.image_frame.bind("<Configure>", lambda _event: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda event: self.canvas.itemconfigure(self.canvas_window, width=event.width))

    def _on_reason_modified(self, _event) -> None:
        if self.reason.edit_modified():
            self.unsaved = True
            self.reason.edit_modified(False)

    def _mark_unsaved(self) -> None:
        self.unsaved = True

    def current_group(self) -> DuplicateGroup:
        return self.groups[self.filtered_indices[self.current_pos]]

    def is_reviewed(self, group: DuplicateGroup) -> bool:
        return self.store.get(group.sha256) is not None

    def matches_filter(self, group: DuplicateGroup) -> bool:
        selected = self.filter_var.get()
        if selected == "All":
            return True
        if selected == "Unreviewed":
            return not self.is_reviewed(group)
        if selected == "Reviewed":
            return self.is_reviewed(group)
        if selected == "Class Conflict":
            return group.class_conflict
        if selected == "Cross-Split":
            return group.cross_split
        if selected == "Mixed":
            return group.classification == "MIXED"
        if selected == "Different Object Selection":
            return "different object" in group.iou_severity.lower() or "different objects" in group.difference_appearance
        if selected == "Same Object Different Box":
            return group.classification == "SAME_OBJECT_DIFFERENT_BOX"
        return True

    def apply_filter(self, start_first_unreviewed: bool = False) -> None:
        if not self._confirm_discard_unsaved():
            return
        self.filtered_indices = [idx for idx, group in enumerate(self.groups) if self.matches_filter(group)]
        if not self.filtered_indices:
            self.filtered_indices = list(range(len(self.groups)))
            self.filter_var.set("All")
        if start_first_unreviewed:
            reviewed = self.store.reviewed_hashes()
            for pos, idx in enumerate(self.filtered_indices):
                if self.groups[idx].sha256 not in reviewed:
                    self.current_pos = pos
                    break
            else:
                self.current_pos = 0
        else:
            self.current_pos = 0
        self.unsaved = False
        self.load_current_into_form()

    def load_current_into_form(self) -> None:
        group = self.current_group()
        record = self.store.get(group.sha256)
        self.decision_var.set(record.decision if record else "MANUAL_RESOLUTION")
        self.canonical_var.set(record.canonical_source if record and record.canonical_source else "")
        self.reason.delete("1.0", "end")
        self.reason.insert("1.0", record.reason if record else "")
        self.reason.edit_modified(False)
        self.merge_vars.clear()
        for child in self.canonical_frame.winfo_children():
            child.destroy()
        for child in self.merge_frame.winfo_children():
            child.destroy()
        merge_sources = set(record.merge_sources if record else [])
        for source in group.sources:
            ttk.Radiobutton(
                self.canonical_frame,
                text=source.filename,
                variable=self.canonical_var,
                value=source.filename,
                command=self._mark_unsaved,
            ).pack(anchor="w")
            var = tk.BooleanVar(value=source.filename in merge_sources)
            self.merge_vars[source.filename] = var
            ttk.Checkbutton(
                self.merge_frame,
                text=source.filename,
                variable=var,
                command=self._mark_unsaved,
            ).pack(anchor="w")
        self.render_group()
        self.update_status()
        self.unsaved = False

    def render_group(self) -> None:
        for child in self.image_frame.winfo_children():
            child.destroy()
        self.photo_refs.clear()
        group = self.current_group()
        conflict_count = int(group.metrics.get("class_conflicts", 0) or 0)
        if group.class_conflict or conflict_count:
            self.warning_label.configure(text=f"CLASS CONFLICT DETECTED ({conflict_count})")
        else:
            self.warning_label.configure(text="")
        cols = 2 if len(group.sources) <= 4 else 3
        for index, source in enumerate(group.sources):
            tile = render_source(source, max_size=(500, 360))
            photo = ImageTk.PhotoImage(tile)
            self.photo_refs.append(photo)
            label = ttk.Label(self.image_frame, image=photo)
            label.grid(row=index // cols, column=index % cols, padx=8, pady=8, sticky="n")

    def update_status(self) -> None:
        group = self.current_group()
        summary = self.store.summary(self.groups)
        reviewed_marker = "reviewed" if self.is_reviewed(group) else "unreviewed"
        self.info_text.set(
            f"Group {self.current_pos + 1} / {len(self.filtered_indices)} "
            f"(global {self.groups.index(group) + 1} / {len(self.groups)})\n\n"
            f"SHA-256:\n{group.sha256}\n\n"
            f"Copies: {len(group.sources)}\n"
            f"Splits: {', '.join(group.splits)}\n"
            f"Classification: {group.classification}\n"
            f"IoU severity: {group.iou_severity}\n"
            f"Cross-split: {'YES' if group.cross_split else 'NO'}\n"
            f"Class conflicts: {'YES' if group.class_conflict else 'NO'} "
            f"({group.metrics.get('class_conflicts', 0)})\n"
            f"Matched boxes: {group.metrics.get('matched_boxes', 0)}\n"
            f"Unmatched boxes: {group.metrics.get('unmatched_boxes', 0)}\n"
            f"Mean IoU: {group.metrics.get('mean_iou')}\n"
            f"Status: {reviewed_marker}"
        )
        counts = summary["decision_counts"]
        self.status_text.set(
            f"Reviewed: {summary['reviewed']} / {summary['total']}\n"
            f"Remaining: {summary['unreviewed']}\n\n"
            f"KEEP_CANONICAL: {counts['KEEP_CANONICAL']}\n"
            f"MERGE_ANNOTATIONS: {counts['MERGE_ANNOTATIONS']}\n"
            f"MANUAL_RESOLUTION: {counts['MANUAL_RESOLUTION']}\n"
            f"EXCLUDE_GROUP: {counts['EXCLUDE_GROUP']}\n\n"
            f"Class-conflict reviewed: {summary['class_conflict_reviewed']} / {summary['class_conflict_total']}\n"
            f"Cross-split reviewed: {summary['cross_split_reviewed']} / {summary['cross_split_total']}"
        )

    def collect_decision(self):
        decision = self.decision_var.get()
        canonical = self.canonical_var.get() or None
        merge_sources = [source for source, var in self.merge_vars.items() if var.get()]
        reason = self.reason.get("1.0", "end").strip()
        return decision, canonical, merge_sources, reason

    def save_current(self) -> bool:
        group = self.current_group()
        decision, canonical, merge_sources, reason = self.collect_decision()
        try:
            self.store.set_decision(
                sha256=group.sha256,
                decision=decision,
                source_ids=group.source_ids,
                canonical_source=canonical,
                merge_sources=merge_sources,
                reason=reason,
            )
        except DecisionValidationError as exc:
            messagebox.showerror("Invalid Decision", str(exc))
            return False
        self.unsaved = False
        self.update_status()
        return True

    def save_and_next(self) -> None:
        if self.save_current():
            self.next_group(force=True)

    def previous_group(self) -> None:
        if not self._confirm_discard_unsaved():
            return
        self.current_pos = max(0, self.current_pos - 1)
        self.load_current_into_form()

    def next_group(self, force: bool = False) -> None:
        if not force and not self._confirm_discard_unsaved():
            return
        self.current_pos = min(len(self.filtered_indices) - 1, self.current_pos + 1)
        self.load_current_into_form()

    def jump_to_group(self) -> None:
        if not self._confirm_discard_unsaved():
            return
        try:
            target = int(self.jump_var.get())
        except ValueError:
            messagebox.showerror("Invalid Jump", "Enter a numeric group number.")
            return
        if target < 1 or target > len(self.groups):
            messagebox.showerror("Invalid Jump", f"Group must be between 1 and {len(self.groups)}.")
            return
        global_index = target - 1
        if global_index not in self.filtered_indices:
            self.filter_var.set("All")
            self.filtered_indices = list(range(len(self.groups)))
        self.current_pos = self.filtered_indices.index(global_index)
        self.load_current_into_form()

    def export_summary(self) -> None:
        output = self.project_root / "docs" / "dataset" / "adjudication" / "adjudication_summary.md"
        self.store.export_summary(self.groups, output)
        messagebox.showinfo("Export Complete", f"Summary written to:\n{output}")

    def _confirm_discard_unsaved(self) -> bool:
        if not self.unsaved:
            return True
        result = messagebox.askyesnocancel("Unsaved Changes", "Save changes before leaving this group?")
        if result is None:
            return False
        if result:
            return self.save_current()
        self.unsaved = False
        return True

    def on_close(self) -> None:
        if self._confirm_discard_unsaved():
            self.destroy()


def launch(project_root: Path) -> None:
    app = AdjudicationApp(project_root)
    app.mainloop()
