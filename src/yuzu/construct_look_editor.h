// SPDX-FileCopyrightText: 2026 birdman311
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>

#include <QElapsedTimer>
#include <QList>
#include <QPointer>
#include <QWidget>

#include "yuzu/construct_looks.h"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QFontComboBox;
class QFormLayout;
class QLabel;
class QMainWindow;
class QPlainTextEdit;
class QPushButton;
class QSlider;
class QSpinBox;
class QStackedWidget;

// "Edit Look": a see-through layer over the main window plus a small floating inspector.
// Click a part of the window (menu bar, status bar, game list, header, buttons, filter bar,
// glyph ribbons) to style it, or click a text box / sticker on the game list to move, turn and
// scale it with the mouse or with G / R / S (Esc cancels, Enter or a click confirms; X deletes,
// Shift+D duplicates, Ctrl+Z undoes).
class LookEditor : public QWidget {
public:
    struct Targets {
        QWidget* game_list = nullptr;
        QWidget* menu_ribbon = nullptr;
        QWidget* status_ribbon = nullptr;
    };
    // Called once when the editor closes; `saved` says whether the look file was written.
    using DoneCallback = std::function<void(bool saved, const ConstructLooks::Look& look)>;

    LookEditor(QMainWindow* main_window, const Targets& targets, const ConstructLooks::Look& look,
               DoneCallback done);
    ~LookEditor() override;

    void Cancel();

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;
    void paintEvent(QPaintEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;

private:
    enum class Sel { None, Part, Ribbon, Item };
    enum class Mode { None, Move, Rotate, Scale };
    struct Hit {
        Sel kind = Sel::None;
        QString part;
        int index = -1;
        QRect area;
    };
    struct ColorField {
        QPushButton* button;
        std::function<QColor()> get;
    };

    // hit testing and geometry (overlay coordinates)
    Hit HitAt(const QPoint& at) const;
    QList<QWidget*> PartWidgets(const QString& key) const;
    QRect AreaOf(const QWidget* w) const;
    QRect SelectionArea() const;
    QPolygonF ItemOutline(int index) const;
    QPointF ItemCenter(int index) const;
    QPointF RotateHandle(int index) const;
    QPointF ScaleHandle(int index) const;

    // editing
    void Select(Sel kind, const QString& part, int index);
    void PushUndo(const QString& tag = {});
    void Undo();
    void Redo();
    void ItemsChanged();
    void StyleChanged();
    void BeginTransform(Mode mode, const QPoint& at, bool modal);
    void UpdateTransform(const QPoint& at, Qt::KeyboardModifiers mods);
    void EndTransform(bool keep);
    void AddText();
    void AddSticker();
    void DeleteItem();
    void DuplicateItem(bool grab);
    void Save();
    void Finish(bool saved);

    // inspector
    void BuildInspector();
    QWidget* BuildPartPage();
    QWidget* BuildRibbonPage();
    QWidget* BuildItemPage();
    QPushButton* AddColorRow(QFormLayout* form, const QString& label,
                             std::function<QColor()> get, std::function<void(const QColor&)> set,
                             bool can_clear);
    void RefreshInspector();
    void RefreshTargetCombo();
    void PlaceInspector();
    ConstructLooks::ElementStyle& PartStyle();
    ConstructLooks::LookItem* CurrentItem();
    void CleanPart();
    // An item still placed against an edge (older looks) gets a free x/y at the same spot.
    void FreeAnchor(int index);
    QPointF RelativeCenter(int index) const;
    void NudgeItem(double dx, double dy);
    bool PickPicture(QByteArray* out);

    QMainWindow* host;
    Targets targets;
    ConstructLooks::Look work;
    DoneCallback done_callback;
    bool finished = false;

    Sel sel = Sel::None;
    QString sel_part;
    int sel_index = -1;
    Hit hover;

    Mode mode = Mode::None;
    bool modal = false; // G/R/S started from the keyboard (follows the mouse until confirmed)
    bool axis_x = false;
    bool axis_y = false;
    QPoint start_mouse;
    QPoint last_mouse; // where the mouse last was over the window (G/R/S start there)
    ConstructLooks::LookItem start_item;
    ConstructLooks::Look before_transform;

    QList<ConstructLooks::Look> undo_stack;
    QList<ConstructLooks::Look> redo_stack;
    QString last_undo_tag;
    QElapsedTimer undo_clock;

    // inspector widgets
    QPointer<QWidget> panel;
    bool loading = false;
    QLabel* title_label = nullptr;
    QComboBox* target_combo = nullptr;
    QStackedWidget* pages = nullptr;
    QLabel* status_label = nullptr;
    QList<ColorField> color_fields;
    // part page
    QLabel* part_label = nullptr;
    QCheckBox* part_font_check = nullptr;
    QFontComboBox* part_font_combo = nullptr;
    QSpinBox* part_size_spin = nullptr;
    QComboBox* part_bold_combo = nullptr;
    QSpinBox* part_border_spin = nullptr;
    QSpinBox* part_radius_spin = nullptr;
    QSpinBox* part_padding_spin = nullptr;
    QCheckBox* part_hidden_check = nullptr;
    // ribbon page
    QCheckBox* ribbon_show_check = nullptr;
    QSlider* ribbon_speed_slider = nullptr;
    // item page
    QPlainTextEdit* item_text_edit = nullptr;
    QWidget* item_text_box = nullptr;
    QWidget* item_picture_box = nullptr;
    QCheckBox* item_font_check = nullptr;
    QFontComboBox* item_font_combo = nullptr;
    QSpinBox* item_size_spin = nullptr;
    QCheckBox* item_bold_check = nullptr;
    QCheckBox* item_shadow_check = nullptr;
    QDoubleSpinBox* item_x_spin = nullptr;
    QDoubleSpinBox* item_y_spin = nullptr;
    QDoubleSpinBox* item_rotation_spin = nullptr;
    QDoubleSpinBox* item_scale_spin = nullptr;
    QSlider* item_opacity_slider = nullptr;
    QSpinBox* item_z_spin = nullptr;
};
