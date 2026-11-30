// SPDX-FileCopyrightText: 2026 birdman311
// SPDX-License-Identifier: MIT

#include "yuzu/construct_look_editor.h"

#include <algorithm>
#include <cmath>
#include <numbers>

#include <QAbstractItemView>
#include <QApplication>
#include <QCheckBox>
#include <QColorDialog>
#include <QComboBox>
#include <QCoreApplication>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileDialog>
#include <QFontComboBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QInputDialog>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QMainWindow>
#include <QMenuBar>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSlider>
#include <QSpinBox>
#include <QStackedWidget>
#include <QStatusBar>
#include <QTimer>
#include <QVBoxLayout>
#include <QWheelEvent>

#include "yuzu/construct_backdrop.h"

namespace {

using ConstructLooks::ElementStyle;
using ConstructLooks::LookItem;

constexpr int kHandleRadius = 9;
constexpr int kMaxUndo = 200;
constexpr int kMaxItems = 64;

double Length(const QPointF& v) {
    return std::hypot(v.x(), v.y());
}

double Distance(const QPointF& a, const QPointF& b) {
    return Length(a - b);
}

QString PartLabel(const ConstructLooks::ElementPart& part) {
    return QCoreApplication::translate("ConstructLooks", part.label);
}

int TopZ(const QList<LookItem>& list) {
    int top = 0;
    for (const LookItem& item : list) {
        top = std::max(top, item.z);
    }
    return top;
}

} // namespace

LookEditor::LookEditor(QMainWindow* main_window, const Targets& targets_,
                       const ConstructLooks::Look& look, DoneCallback done)
    : QWidget(main_window), host{main_window}, targets{targets_}, work{look},
      done_callback{std::move(done)} {
    setObjectName(QStringLiteral("ConstructLookEditOverlay"));
    setAttribute(Qt::WA_NoSystemBackground);
    setAutoFillBackground(false);
    setStyleSheet(QStringLiteral("#ConstructLookEditOverlay { background: transparent; border: none; }"));
    setMouseTracking(true);
    setFocusPolicy(Qt::StrongFocus);
    setGeometry(host->rect());
    last_mouse = mapFromGlobal(QCursor::pos());
    host->installEventFilter(this);
    undo_clock.start();

    ConstructBackdrop::Instance().SetEditing(true);
    ConstructLooks::ApplyLookLive(work);

    BuildInspector();
    RefreshTargetCombo();
    RefreshInspector();

    show();
    raise();
    setFocus();
    QTimer::singleShot(0, this, [this] { PlaceInspector(); });
}

LookEditor::~LookEditor() {
    if (panel) {
        delete panel.data();
    }
}

// ---------------------------------------------------------------------------------------------
// geometry

QRect LookEditor::AreaOf(const QWidget* w) const {
    if (!w || !w->isVisible() || w->width() <= 0 || w->height() <= 0) {
        return {};
    }
    return QRect(w->mapTo(host, QPoint(0, 0)), w->size());
}

QList<QWidget*> LookEditor::PartWidgets(const QString& key) const {
    QList<QWidget*> out;
    QWidget* const game_list = targets.game_list;
    if (key == QLatin1String("QMenuBar")) {
        out << host->menuBar();
    } else if (key == QLatin1String("QStatusBar")) {
        out << host->statusBar();
    } else if (key == QLatin1String("QStatusBar QPushButton")) {
        for (QPushButton* button : host->statusBar()->findChildren<QPushButton*>()) {
            out << button;
        }
    } else if (game_list && key == QLatin1String("GameList QAbstractItemView")) {
        for (QAbstractItemView* view : game_list->findChildren<QAbstractItemView*>()) {
            if (!qobject_cast<QHeaderView*>(view)) {
                out << view;
            }
        }
    } else if (game_list && key == QLatin1String("GameList QHeaderView::section")) {
        for (QHeaderView* header : game_list->findChildren<QHeaderView*>()) {
            out << header;
        }
    } else if (game_list && key == QLatin1String("GameListSearchField")) {
        for (QWidget* w : game_list->findChildren<QWidget*>()) {
            if (w->inherits("GameListSearchField")) {
                out << w;
            }
        }
    }
    return out;
}

LookEditor::Hit LookEditor::HitAt(const QPoint& at) const {
    Hit best;
    ConstructBackdrop& backdrop = ConstructBackdrop::Instance();
    if (QWidget* viewport = backdrop.CurrentViewport()) {
        const QRect area = AreaOf(viewport);
        if (area.contains(at)) {
            const int index = backdrop.ItemAt(QPointF(at - area.topLeft()), viewport);
            if (index >= 0) {
                best.kind = Sel::Item;
                best.index = index;
                return best;
            }
        }
    }
    qint64 best_size = -1;
    const auto consider = [&](Sel kind, const QString& part, int index, const QWidget* w) {
        const QRect area = AreaOf(w);
        if (area.isEmpty() || !area.contains(at)) {
            return;
        }
        const qint64 area_size = qint64(area.width()) * area.height();
        if (best_size < 0 || area_size < best_size) {
            best_size = area_size;
            best.kind = kind;
            best.part = part;
            best.index = index;
            best.area = area;
        }
    };
    for (const auto& part : ConstructLooks::ElementParts()) {
        const QString key = QString::fromLatin1(part.key);
        for (const QWidget* w : PartWidgets(key)) {
            consider(Sel::Part, key, -1, w);
        }
    }
    consider(Sel::Ribbon, {}, 0, targets.menu_ribbon);
    consider(Sel::Ribbon, {}, 1, targets.status_ribbon);
    return best;
}

QPointF LookEditor::ItemCenter(int index) const {
    QWidget* viewport = ConstructBackdrop::Instance().CurrentViewport();
    if (!viewport || index < 0 || index >= work.items.size()) {
        return {};
    }
    return QPointF(viewport->mapTo(host, QPoint(0, 0))) +
           ConstructBackdrop::Instance().ItemTransform(index, viewport).map(QPointF(0, 0));
}

QPointF LookEditor::RelativeCenter(int index) const {
    QWidget* viewport = ConstructBackdrop::Instance().CurrentViewport();
    if (!viewport || index < 0 || index >= work.items.size()) {
        return {};
    }
    const QPointF c = ConstructBackdrop::Instance().ItemTransform(index, viewport).map(QPointF(0, 0));
    return {c.x() / std::max(1, viewport->width()), c.y() / std::max(1, viewport->height())};
}

void LookEditor::FreeAnchor(int index) {
    if (index < 0 || index >= work.items.size() || work.items.at(index).anchor.isEmpty()) {
        return;
    }
    const QPointF c = RelativeCenter(index);
    LookItem& item = work.items[index];
    item.x = c.x();
    item.y = c.y();
    item.anchor.clear();
    ConstructBackdrop::Instance().SetItems(work.items);
}

QPolygonF LookEditor::ItemOutline(int index) const {
    ConstructBackdrop& backdrop = ConstructBackdrop::Instance();
    QWidget* viewport = backdrop.CurrentViewport();
    if (!viewport) {
        return {};
    }
    const QPolygonF local = backdrop.ItemTransform(index, viewport).map(QPolygonF(backdrop.ItemBox(index, viewport)));
    return local.translated(QPointF(viewport->mapTo(host, QPoint(0, 0))));
}

QPointF LookEditor::RotateHandle(int index) const {
    ConstructBackdrop& backdrop = ConstructBackdrop::Instance();
    QWidget* viewport = backdrop.CurrentViewport();
    if (!viewport) {
        return {};
    }
    const QPointF offset(viewport->mapTo(host, QPoint(0, 0)));
    const QTransform t = backdrop.ItemTransform(index, viewport);
    const QRectF box = backdrop.ItemBox(index, viewport);
    const QPointF top = t.map(QPointF(0, box.top())) + offset;
    const QPointF center = t.map(QPointF(0, 0)) + offset;
    QPointF dir = top - center;
    const double len = Length(dir);
    dir = len > 0.5 ? dir / len : QPointF(0, -1);
    return top + dir * 26.0;
}

QPointF LookEditor::ScaleHandle(int index) const {
    ConstructBackdrop& backdrop = ConstructBackdrop::Instance();
    QWidget* viewport = backdrop.CurrentViewport();
    if (!viewport) {
        return {};
    }
    const QTransform t = backdrop.ItemTransform(index, viewport);
    return t.map(backdrop.ItemBox(index, viewport).bottomRight()) + QPointF(viewport->mapTo(host, QPoint(0, 0)));
}

QRect LookEditor::SelectionArea() const {
    if (sel == Sel::Ribbon) {
        return AreaOf(sel_index == 0 ? targets.menu_ribbon : targets.status_ribbon);
    }
    QRect area;
    if (sel == Sel::Part) {
        for (const QWidget* w : PartWidgets(sel_part)) {
            area = area.united(AreaOf(w));
        }
    }
    return area;
}

// ---------------------------------------------------------------------------------------------
// painting

void LookEditor::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    const QColor accent = work.accent.isValid() ? work.accent : QColor(0xc9, 0xa1, 0x4a);
    const QColor glow = work.glow.isValid() ? work.glow : QColor(0x46, 0xe3, 0xbf);

    // a thin frame around the window says the editor is on
    QPen frame(accent, 2, Qt::DashLine);
    QColor frame_color = accent;
    frame_color.setAlpha(170);
    frame.setColor(frame_color);
    p.setPen(frame);
    p.setBrush(Qt::NoBrush);
    p.drawRect(QRectF(rect()).adjusted(1, 1, -1, -1));

    // every item gets a faint outline so it can be found
    for (int i = 0; i < work.items.size(); ++i) {
        if (sel == Sel::Item && i == sel_index) {
            continue;
        }
        p.setPen(QPen(QColor(255, 255, 255, 80), 1, Qt::DashLine));
        p.drawPolygon(ItemOutline(i));
    }

    // hover
    if (mode == Mode::None && hover.kind != Sel::None &&
        !(hover.kind == sel && hover.part == sel_part && hover.index == sel_index)) {
        QColor fill = glow;
        fill.setAlpha(40);
        p.setPen(QPen(glow, 1));
        p.setBrush(fill);
        if (hover.kind == Sel::Item) {
            p.drawPolygon(ItemOutline(hover.index));
        } else {
            p.drawRect(QRectF(hover.area).adjusted(0.5, 0.5, -0.5, -0.5));
        }
        p.setBrush(Qt::NoBrush);
    }

    // selection
    if (sel == Sel::Part || sel == Sel::Ribbon) {
        p.setPen(QPen(accent, 2));
        QString name;
        if (sel == Sel::Part) {
            for (const QWidget* w : PartWidgets(sel_part)) {
                const QRect area = AreaOf(w);
                if (!area.isEmpty()) {
                    p.drawRect(QRectF(area).adjusted(1, 1, -1, -1));
                }
            }
            if (const auto* part = ConstructLooks::FindElementPart(sel_part)) {
                name = PartLabel(*part);
            }
        } else {
            const QRect area = SelectionArea();
            p.drawRect(QRectF(area).adjusted(1, 1, -1, -1));
            name = sel_index == 0 ? tr("Glyphs (menu bar)") : tr("Glyphs (status bar)");
        }
        const QRect area = SelectionArea();
        if (!area.isEmpty() && !name.isEmpty()) {
            const QFontMetrics fm(font());
            const QRect tag(0, 0, fm.horizontalAdvance(name) + 12, fm.height() + 4);
            QRect placed = tag.translated(area.left() + 4, area.bottom() + 3);
            if (placed.bottom() > height() - 2) {
                placed.moveBottom(area.top() - 3);
            }
            p.setPen(Qt::NoPen);
            p.setBrush(accent);
            p.drawRoundedRect(placed, 4, 4);
            p.setPen(Qt::black);
            p.drawText(placed, Qt::AlignCenter, name);
            p.setBrush(Qt::NoBrush);
        }
    } else if (sel == Sel::Item && sel_index >= 0 && sel_index < work.items.size()) {
        const QPolygonF outline = ItemOutline(sel_index);
        p.setPen(QPen(accent, 2));
        p.drawPolygon(outline);
        if (outline.size() >= 4) {
            const QPointF top_mid = (outline[0] + outline[1]) / 2.0;
            const QPointF rotate = RotateHandle(sel_index);
            const QPointF scale = ScaleHandle(sel_index);
            p.drawLine(top_mid, rotate);
            p.setBrush(glow);
            p.setPen(QPen(Qt::black, 1));
            p.drawEllipse(rotate, 6.5, 6.5);
            p.setBrush(accent);
            p.drawRect(QRectF(scale - QPointF(5.5, 5.5), QSizeF(11, 11)));
            p.setBrush(Qt::NoBrush);
        }
    }

    // badge and what the keys do right now
    QString note = tr("EDIT LOOK");
    if (mode != Mode::None) {
        const QString what = mode == Mode::Move ? tr("Move") : mode == Mode::Rotate ? tr("Turn") : tr("Size");
        const LookItem* item = sel_index >= 0 && sel_index < work.items.size() ? &work.items.at(sel_index) : nullptr;
        QString value;
        if (item) {
            value = mode == Mode::Move     ? tr("%1%, %2%").arg(item->x * 100, 0, 'f', 1).arg(item->y * 100, 0, 'f', 1)
                    : mode == Mode::Rotate ? tr("%1 degrees").arg(item->rotation, 0, 'f', 1)
                                           : tr("x%1").arg(item->scale, 0, 'f', 2);
        }
        const QString lock = axis_x ? tr(" (along X)") : axis_y ? tr(" (along Y)") : QString();
        note = modal ? tr("%1%2: %3   Click/Enter confirms, Esc or right click cancels, Ctrl snaps")
                           .arg(what, lock, value)
                     : tr("%1: %2   Ctrl snaps, Esc cancels").arg(what, value);
    }
    const QFontMetrics fm(font());
    QRect pill(0, 0, fm.horizontalAdvance(note) + 20, fm.height() + 8);
    pill.moveCenter(QPoint(width() / 2, mode != Mode::None ? height() - pill.height() : 0));
    pill.moveTop(mode != Mode::None ? height() - pill.height() - 30 : 2);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 190));
    p.drawRoundedRect(pill, 8, 8);
    p.setPen(mode != Mode::None ? glow : accent);
    p.drawText(pill, Qt::AlignCenter, note);
}

// ---------------------------------------------------------------------------------------------
// mouse and keys

void LookEditor::mousePressEvent(QMouseEvent* event) {
    setFocus();
    const QPoint at = event->position().toPoint();
    last_mouse = at;
    if (mode != Mode::None) {
        EndTransform(event->button() == Qt::LeftButton);
        return;
    }
    if (event->button() != Qt::LeftButton) {
        return;
    }
    if (sel == Sel::Item && sel_index >= 0 && sel_index < work.items.size()) {
        if (Distance(at, RotateHandle(sel_index)) <= kHandleRadius) {
            BeginTransform(Mode::Rotate, at, false);
            return;
        }
        if (Distance(at, ScaleHandle(sel_index)) <= kHandleRadius) {
            BeginTransform(Mode::Scale, at, false);
            return;
        }
    }
    const Hit hit = HitAt(at);
    Select(hit.kind, hit.part, hit.index);
    if (hit.kind == Sel::Item) {
        BeginTransform(Mode::Move, at, false);
    }
}

void LookEditor::mouseMoveEvent(QMouseEvent* event) {
    const QPoint at = event->position().toPoint();
    last_mouse = at;
    if (mode != Mode::None) {
        UpdateTransform(at, event->modifiers());
        return;
    }
    const Hit hit = HitAt(at);
    if (hit.kind != hover.kind || hit.part != hover.part || hit.index != hover.index || hit.area != hover.area) {
        hover = hit;
        update();
    }
    Qt::CursorShape shape = Qt::ArrowCursor;
    if (sel == Sel::Item && sel_index >= 0 && sel_index < work.items.size() &&
        Distance(at, RotateHandle(sel_index)) <= kHandleRadius) {
        shape = Qt::CrossCursor;
    } else if (sel == Sel::Item && sel_index >= 0 && sel_index < work.items.size() &&
               Distance(at, ScaleHandle(sel_index)) <= kHandleRadius) {
        shape = Qt::SizeFDiagCursor;
    } else if (hit.kind == Sel::Item) {
        shape = Qt::SizeAllCursor;
    } else if (hit.kind != Sel::None) {
        shape = Qt::PointingHandCursor;
    }
    setCursor(shape);
}

void LookEditor::mouseReleaseEvent(QMouseEvent* event) {
    if (mode != Mode::None && !modal && event->button() == Qt::LeftButton) {
        EndTransform(true);
    }
}

void LookEditor::wheelEvent(QWheelEvent* event) {
    // scrolling still scrolls the game list under the editor
    setAttribute(Qt::WA_TransparentForMouseEvents, true);
    QWidget* target = host->childAt(event->position().toPoint());
    setAttribute(Qt::WA_TransparentForMouseEvents, false);
    if (target && target != this && !isAncestorOf(target)) {
        QWheelEvent forwarded(target->mapFrom(host, event->position()), event->globalPosition(),
                              event->pixelDelta(), event->angleDelta(), event->buttons(),
                              event->modifiers(), event->phase(), event->inverted());
        QApplication::sendEvent(target, &forwarded);
        QTimer::singleShot(0, this, [this] { update(); });
    }
}

void LookEditor::keyPressEvent(QKeyEvent* event) {
    const int key = event->key();
    const Qt::KeyboardModifiers mods = event->modifiers();
    const bool ctrl = mods.testFlag(Qt::ControlModifier);
    const bool shift = mods.testFlag(Qt::ShiftModifier);
    if (ctrl && key == Qt::Key_Z) {
        shift ? Redo() : Undo();
        return;
    }
    if (ctrl && key == Qt::Key_Y) {
        Redo();
        return;
    }
    if (ctrl && key == Qt::Key_S) {
        Save();
        return;
    }
    if (mode != Mode::None) {
        if (key == Qt::Key_Escape) {
            EndTransform(false);
        } else if (key == Qt::Key_Return || key == Qt::Key_Enter || key == Qt::Key_Space) {
            EndTransform(true);
        } else if (modal && mode == Mode::Move && (key == Qt::Key_X || key == Qt::Key_Y)) {
            const bool on_x = key == Qt::Key_X;
            axis_x = on_x ? !axis_x : false;
            axis_y = on_x ? false : !axis_y;
            UpdateTransform(last_mouse, mods);
        }
        return;
    }
    const bool item = sel == Sel::Item && CurrentItem() != nullptr;
    if (item && !ctrl) {
        const double step = shift ? 10.0 : 1.0;
        switch (key) {
        case Qt::Key_G:
            BeginTransform(Mode::Move, last_mouse, true);
            return;
        case Qt::Key_R:
            BeginTransform(Mode::Rotate, last_mouse, true);
            return;
        case Qt::Key_S:
            BeginTransform(Mode::Scale, last_mouse, true);
            return;
        case Qt::Key_X:
        case Qt::Key_Delete:
            DeleteItem();
            return;
        case Qt::Key_D:
            if (shift) {
                DuplicateItem(true);
                return;
            }
            break;
        case Qt::Key_Left:
            NudgeItem(-step, 0);
            return;
        case Qt::Key_Right:
            NudgeItem(step, 0);
            return;
        case Qt::Key_Up:
            NudgeItem(0, -step);
            return;
        case Qt::Key_Down:
            NudgeItem(0, step);
            return;
        case Qt::Key_PageUp:
        case Qt::Key_PageDown:
            PushUndo();
            CurrentItem()->z += key == Qt::Key_PageUp ? 1 : -1;
            ItemsChanged();
            RefreshInspector();
            return;
        default:
            break;
        }
    }
    if (key == Qt::Key_Escape) {
        Select(Sel::None, {}, -1);
        return;
    }
    QWidget::keyPressEvent(event);
}

bool LookEditor::eventFilter(QObject* watched, QEvent* event) {
    if (watched == host) {
        switch (event->type()) {
        case QEvent::Resize:
            setGeometry(host->rect());
            raise();
            PlaceInspector();
            break;
        case QEvent::Move:
            PlaceInspector();
            break;
        case QEvent::Close:
            Cancel();
            break;
        case QEvent::LayoutRequest:
            QTimer::singleShot(0, this, [this] { update(); });
            break;
        default:
            break;
        }
    }
    return QWidget::eventFilter(watched, event);
}

// ---------------------------------------------------------------------------------------------
// editing

LookItem* LookEditor::CurrentItem() {
    if (sel != Sel::Item || sel_index < 0 || sel_index >= work.items.size()) {
        return nullptr;
    }
    return &work.items[sel_index];
}

ElementStyle& LookEditor::PartStyle() {
    return work.elements[sel_part];
}

void LookEditor::CleanPart() {
    if (work.elements.value(sel_part).IsEmpty()) {
        work.elements.remove(sel_part);
    }
}

void LookEditor::Select(Sel kind, const QString& part, int index) {
    if (mode != Mode::None) {
        EndTransform(true);
    }
    sel = kind;
    sel_part = kind == Sel::Part ? part : QString();
    sel_index = kind == Sel::Item || kind == Sel::Ribbon ? index : -1;
    RefreshTargetCombo();
    RefreshInspector();
    update();
}

void LookEditor::PushUndo(const QString& tag) {
    // Quick runs of the same change (typing, spin box steps) undo as one step.
    if (!tag.isEmpty() && tag == last_undo_tag && undo_clock.elapsed() < 1200) {
        undo_clock.restart();
        return;
    }
    undo_stack.append(work);
    while (undo_stack.size() > kMaxUndo) {
        undo_stack.removeFirst();
    }
    redo_stack.clear();
    last_undo_tag = tag;
    undo_clock.restart();
}

void LookEditor::Undo() {
    if (mode != Mode::None) {
        EndTransform(false);
        return;
    }
    if (undo_stack.isEmpty()) {
        return;
    }
    redo_stack.append(work);
    const bool style_changed = !(undo_stack.last().elements == work.elements) ||
                               undo_stack.last().ribbon_color != work.ribbon_color ||
                               undo_stack.last().ribbon_top != work.ribbon_top ||
                               undo_stack.last().ribbon_bottom != work.ribbon_bottom ||
                               undo_stack.last().ribbon_speed != work.ribbon_speed ||
                               undo_stack.last().ribbons != work.ribbons;
    work = undo_stack.takeLast();
    last_undo_tag.clear();
    if (style_changed) {
        StyleChanged();
    }
    if (sel == Sel::Item && sel_index >= work.items.size()) {
        sel = Sel::None;
        sel_index = -1;
    }
    ItemsChanged();
    RefreshInspector();
}

void LookEditor::Redo() {
    if (mode != Mode::None || redo_stack.isEmpty()) {
        return;
    }
    undo_stack.append(work);
    work = redo_stack.takeLast();
    last_undo_tag.clear();
    StyleChanged();
    if (sel == Sel::Item && sel_index >= work.items.size()) {
        sel = Sel::None;
        sel_index = -1;
    }
    ItemsChanged();
    RefreshInspector();
}

void LookEditor::ItemsChanged() {
    ConstructBackdrop::Instance().SetItems(work.items);
    RefreshTargetCombo();
    update();
}

void LookEditor::StyleChanged() {
    ConstructLooks::ApplyLookStyle(work);
    // parts change size after the new style is laid out
    QTimer::singleShot(0, this, [this] {
        raise();
        update();
    });
}

void LookEditor::NudgeItem(double dx, double dy) {
    LookItem* item = CurrentItem();
    QWidget* viewport = ConstructBackdrop::Instance().CurrentViewport();
    if (!item || !viewport) {
        return;
    }
    PushUndo(QStringLiteral("nudge"));
    FreeAnchor(sel_index);
    item = CurrentItem();
    item->x += dx / std::max(1, viewport->width());
    item->y += dy / std::max(1, viewport->height());
    ItemsChanged();
    RefreshInspector();
}

void LookEditor::BeginTransform(Mode new_mode, const QPoint& at, bool is_modal) {
    LookItem* item = CurrentItem();
    if (!item || !ConstructBackdrop::Instance().CurrentViewport()) {
        return;
    }
    before_transform = work;
    FreeAnchor(sel_index);
    item = CurrentItem();
    start_item = *item;
    start_mouse = at;
    mode = new_mode;
    modal = is_modal;
    axis_x = false;
    axis_y = false;
    update();
}

void LookEditor::UpdateTransform(const QPoint& at, Qt::KeyboardModifiers mods) {
    LookItem* item = CurrentItem();
    QWidget* viewport = ConstructBackdrop::Instance().CurrentViewport();
    if (!item || !viewport) {
        return;
    }
    const bool snap = mods.testFlag(Qt::ControlModifier);
    const QPointF center = QPointF(viewport->mapTo(host, QPoint(0, 0))) +
                           QPointF(start_item.x * viewport->width(), start_item.y * viewport->height());
    if (mode == Mode::Move) {
        QPointF delta = QPointF(at - start_mouse);
        if (axis_x) {
            delta.setY(0);
        }
        if (axis_y) {
            delta.setX(0);
        }
        double x = start_item.x + delta.x() / std::max(1, viewport->width());
        double y = start_item.y + delta.y() / std::max(1, viewport->height());
        if (snap) {
            x = std::round(x * 40.0) / 40.0; // 2.5% steps
            y = std::round(y * 40.0) / 40.0;
        }
        item->x = std::clamp(x, -1.0, 2.0);
        item->y = std::clamp(y, -1.0, 2.0);
    } else if (mode == Mode::Rotate) {
        const QPointF a = QPointF(start_mouse) - center;
        const QPointF b = QPointF(at) - center;
        const double turn = (std::atan2(b.y(), b.x()) - std::atan2(a.y(), a.x())) * 180.0 / std::numbers::pi;
        double angle = std::remainder(start_item.rotation + turn, 360.0);
        if (snap) {
            angle = std::round(angle / 15.0) * 15.0;
        }
        item->rotation = angle;
    } else if (mode == Mode::Scale) {
        const double from = std::max(4.0, Distance(QPointF(start_mouse), center));
        double factor = start_item.scale * Distance(QPointF(at), center) / from;
        if (snap) {
            factor = std::round(factor * 10.0) / 10.0;
        }
        item->scale = std::clamp(factor, 0.02, 50.0);
    }
    ConstructBackdrop::Instance().SetItems(work.items);
    update();
    RefreshInspector();
}

void LookEditor::EndTransform(bool keep) {
    if (mode == Mode::None) {
        return;
    }
    LookItem* item = CurrentItem();
    if (item) {
        if (!keep) {
            *item = start_item;
        } else if (!(*item == start_item)) {
            undo_stack.append(before_transform);
            while (undo_stack.size() > kMaxUndo) {
                undo_stack.removeFirst();
            }
            redo_stack.clear();
            last_undo_tag.clear();
        }
    }
    mode = Mode::None;
    modal = false;
    axis_x = false;
    axis_y = false;
    ConstructBackdrop::Instance().SetItems(work.items);
    RefreshInspector();
    update();
}

bool LookEditor::PickPicture(QByteArray* out) {
    const QString path = QFileDialog::getOpenFileName(
        panel, tr("Choose a sticker or picture"), QString(),
        tr("Pictures (*.png *.jpg *.jpeg *.webp *.bmp *.gif)"));
    if (path.isEmpty()) {
        return false;
    }
    QFile file(path);
    if (!file.open(QFile::ReadOnly) || file.size() > ConstructLooks::MaxImageBytes) {
        QMessageBox::warning(panel, tr("Edit Look"), tr("Pick a picture smaller than 15 MB."));
        return false;
    }
    const QByteArray bytes = file.readAll();
    if (QImage::fromData(bytes).isNull()) {
        QMessageBox::warning(panel, tr("Edit Look"), tr("That file is not a picture Construct can read."));
        return false;
    }
    *out = bytes;
    return true;
}

void LookEditor::AddText() {
    if (work.items.size() >= kMaxItems) {
        return;
    }
    bool ok = false;
    const QString words = QInputDialog::getText(panel, tr("Add text"), tr("Text"), QLineEdit::Normal,
                                                tr("My text"), &ok);
    if (!ok || words.trimmed().isEmpty()) {
        return;
    }
    PushUndo();
    LookItem item;
    item.kind = LookItem::Kind::Text;
    item.text = words.left(500);
    item.color = work.text;
    item.z = TopZ(work.items) + 1;
    work.items.append(item);
    ItemsChanged();
    Select(Sel::Item, {}, static_cast<int>(work.items.size()) - 1);
}

void LookEditor::AddSticker() {
    if (work.items.size() >= kMaxItems) {
        return;
    }
    QByteArray bytes;
    if (!PickPicture(&bytes)) {
        return;
    }
    PushUndo();
    LookItem item;
    item.kind = LookItem::Kind::Image;
    item.image = bytes;
    item.z = TopZ(work.items) + 1;
    work.items.append(item);
    ItemsChanged();
    Select(Sel::Item, {}, static_cast<int>(work.items.size()) - 1);
}

void LookEditor::DeleteItem() {
    if (!CurrentItem()) {
        return;
    }
    PushUndo();
    work.items.removeAt(sel_index);
    sel = Sel::None;
    sel_index = -1;
    ItemsChanged();
    RefreshInspector();
}

void LookEditor::DuplicateItem(bool grab) {
    const LookItem* item = CurrentItem();
    if (!item || work.items.size() >= kMaxItems) {
        return;
    }
    PushUndo();
    const QPointF center = RelativeCenter(sel_index);
    LookItem copy = *item;
    copy.anchor.clear();
    copy.x = center.x() + 0.03;
    copy.y = center.y();
    copy.y += 0.03;
    copy.z = TopZ(work.items) + 1;
    work.items.append(copy);
    ItemsChanged();
    Select(Sel::Item, {}, static_cast<int>(work.items.size()) - 1);
    if (grab) {
        BeginTransform(Mode::Move, last_mouse, true);
    }
}

void LookEditor::Save() {
    if (mode != Mode::None) {
        EndTransform(true);
    }
    ConstructLooks::Look saved = work;
    QString error;
    if (!ConstructLooks::SaveLook(saved, &error)) {
        QMessageBox::warning(panel, tr("Edit Look"), tr("Could not save the look:\n%1").arg(error));
        return;
    }
    work = saved;
    Finish(true);
}

void LookEditor::Cancel() {
    Finish(false);
}

void LookEditor::Finish(bool saved) {
    if (finished) {
        return;
    }
    finished = true;
    mode = Mode::None;
    host->removeEventFilter(this);
    ConstructBackdrop::Instance().SetEditing(false);
    if (panel) {
        panel->hide();
        panel->deleteLater();
    }
    hide();
    DoneCallback callback = std::move(done_callback);
    const ConstructLooks::Look result = work;
    deleteLater();
    if (callback) {
        callback(saved, result);
    }
}

// ---------------------------------------------------------------------------------------------
// inspector

void LookEditor::PlaceInspector() {
    if (!panel || !host) {
        return;
    }
    panel->adjustSize();
    const QPoint corner = host->mapToGlobal(QPoint(std::max(0, host->width() - panel->width() - 24), 70));
    panel->move(corner);
}

QPushButton* LookEditor::AddColorRow(QFormLayout* form, const QString& label,
                                     std::function<QColor()> get,
                                     std::function<void(const QColor&)> set, bool can_clear) {
    auto* row = new QWidget;
    auto* row_layout = new QHBoxLayout(row);
    row_layout->setContentsMargins(0, 0, 0, 0);
    auto* button = new QPushButton;
    button->setMinimumWidth(110);
    row_layout->addWidget(button, 1);
    connect(button, &QPushButton::clicked, this, [this, get, set, label] {
        const QColor now = get();
        const QColor chosen = QColorDialog::getColor(now.isValid() ? now : QColor(Qt::white), panel, label);
        if (chosen.isValid()) {
            set(chosen);
        }
    });
    if (can_clear) {
        auto* clear = new QPushButton(tr("Reset"));
        clear->setToolTip(tr("Use the theme's own colour"));
        row_layout->addWidget(clear);
        connect(clear, &QPushButton::clicked, this, [set] { set(QColor()); });
    }
    form->addRow(label, row);
    color_fields.append({button, std::move(get)});
    return button;
}

void LookEditor::BuildInspector() {
    panel = new QWidget(host, Qt::Tool | Qt::CustomizeWindowHint | Qt::WindowTitleHint);
    panel->setWindowTitle(tr("Edit Look"));
    panel->setObjectName(QStringLiteral("ConstructLookInspector"));
    panel->setMinimumWidth(330);
    auto* layout = new QVBoxLayout(panel);

    title_label = new QLabel;
    QFont title_font = title_label->font();
    title_font.setBold(true);
    title_label->setFont(title_font);
    layout->addWidget(title_label);

    auto* target_row = new QHBoxLayout;
    target_row->addWidget(new QLabel(tr("Part")));
    target_combo = new QComboBox;
    target_row->addWidget(target_combo, 1);
    layout->addLayout(target_row);
    connect(target_combo, &QComboBox::currentIndexChanged, this, [this](int) {
        if (loading) {
            return;
        }
        const QString value = target_combo->currentData().toString();
        if (value.startsWith(QLatin1String("part:"))) {
            Select(Sel::Part, value.mid(5), -1);
        } else if (value.startsWith(QLatin1String("ribbon:"))) {
            Select(Sel::Ribbon, {}, value.mid(7).toInt());
        } else if (value.startsWith(QLatin1String("item:"))) {
            Select(Sel::Item, {}, value.mid(5).toInt());
        } else {
            Select(Sel::None, {}, -1);
        }
    });

    pages = new QStackedWidget;
    auto* empty = new QLabel(tr("Click a part of the window to style it, or a text or sticker on "
                                "the game list to move it.\n\nNothing here yet? Add text or a "
                                "sticker below."));
    empty->setWordWrap(true);
    empty->setAlignment(Qt::AlignTop | Qt::AlignLeft);
    pages->addWidget(empty);
    pages->addWidget(BuildPartPage());
    pages->addWidget(BuildRibbonPage());
    pages->addWidget(BuildItemPage());
    layout->addWidget(pages, 1);

    auto* add_row = new QHBoxLayout;
    auto* add_text = new QPushButton(tr("Add text"));
    auto* add_sticker = new QPushButton(tr("Add sticker..."));
    auto* undo = new QPushButton(tr("Undo"));
    undo->setToolTip(tr("Ctrl+Z (Ctrl+Shift+Z redoes)"));
    add_row->addWidget(add_text);
    add_row->addWidget(add_sticker);
    add_row->addStretch(1);
    add_row->addWidget(undo);
    layout->addLayout(add_row);
    connect(add_text, &QPushButton::clicked, this, [this] { AddText(); });
    connect(add_sticker, &QPushButton::clicked, this, [this] { AddSticker(); });
    connect(undo, &QPushButton::clicked, this, [this] { Undo(); });

    status_label = new QLabel(
        tr("Text and stickers: drag to move, the square sizes, the round handle turns. With one "
           "selected (click the window first): G move, R turn, S size, X/Y lock the move, Ctrl "
           "snaps, Enter or click confirms, Esc cancels, X deletes, Shift+D duplicates, arrows "
           "nudge, Page Up/Down change the layer, Ctrl+Z undoes."));
    status_label->setWordWrap(true);
    QFont hint_font = status_label->font();
    hint_font.setPointSizeF(std::max(7.0, hint_font.pointSizeF() - 1.0));
    status_label->setFont(hint_font);
    layout->addWidget(status_label);

    auto* end_row = new QHBoxLayout;
    auto* save = new QPushButton(tr("Save"));
    auto* cancel = new QPushButton(tr("Cancel"));
    save->setDefault(true);
    end_row->addStretch(1);
    end_row->addWidget(save);
    end_row->addWidget(cancel);
    layout->addLayout(end_row);
    connect(save, &QPushButton::clicked, this, [this] { Save(); });
    connect(cancel, &QPushButton::clicked, this, [this] { Cancel(); });

    panel->show();
}

QWidget* LookEditor::BuildPartPage() {
    auto* page = new QWidget;
    auto* form = new QFormLayout(page);
    form->setContentsMargins(0, 0, 0, 0);
    part_label = new QLabel;
    form->addRow(part_label);

    const auto part_value = [this] { return work.elements.value(sel_part); };
    const auto change = [this](const QString& tag, const std::function<void(ElementStyle&)>& apply) {
        if (loading || sel != Sel::Part) {
            return;
        }
        PushUndo(QStringLiteral("part:") + sel_part + QLatin1Char(':') + tag);
        apply(PartStyle());
        CleanPart();
        StyleChanged();
        RefreshInspector();
    };

    AddColorRow(form, tr("Background"), [part_value] { return part_value().background; },
                [change](const QColor& c) { change(QStringLiteral("bg"), [c](ElementStyle& e) { e.background = c; }); },
                true);
    AddColorRow(form, tr("Text colour"), [part_value] { return part_value().text; },
                [change](const QColor& c) { change(QStringLiteral("text"), [c](ElementStyle& e) { e.text = c; }); },
                true);

    part_font_check = new QCheckBox(tr("Own font"));
    part_font_combo = new QFontComboBox;
    form->addRow(part_font_check, part_font_combo);
    connect(part_font_check, &QCheckBox::toggled, this, [this, change](bool on) {
        const QString family = on ? part_font_combo->currentFont().family() : QString();
        change(QStringLiteral("font"), [family](ElementStyle& e) { e.font_family = family; });
    });
    connect(part_font_combo, &QFontComboBox::currentFontChanged, this, [this, change](const QFont& f) {
        if (!part_font_check->isChecked()) {
            return;
        }
        const QString family = f.family();
        change(QStringLiteral("font"), [family](ElementStyle& e) { e.font_family = family; });
    });

    part_size_spin = new QSpinBox;
    part_size_spin->setRange(0, 40);
    part_size_spin->setSpecialValueText(tr("Theme"));
    part_size_spin->setSuffix(tr(" pt"));
    form->addRow(tr("Font size"), part_size_spin);
    connect(part_size_spin, &QSpinBox::valueChanged, this, [change](int v) {
        change(QStringLiteral("size"), [v](ElementStyle& e) { e.font_size = v; });
    });

    part_bold_combo = new QComboBox;
    part_bold_combo->addItem(tr("Theme"), -1);
    part_bold_combo->addItem(tr("Normal"), 0);
    part_bold_combo->addItem(tr("Bold"), 1);
    form->addRow(tr("Weight"), part_bold_combo);
    connect(part_bold_combo, &QComboBox::currentIndexChanged, this, [this, change](int) {
        const int v = part_bold_combo->currentData().toInt();
        change(QStringLiteral("bold"), [v](ElementStyle& e) { e.bold = v; });
    });

    AddColorRow(form, tr("Border colour"), [part_value] { return part_value().border; },
                [change](const QColor& c) { change(QStringLiteral("border"), [c](ElementStyle& e) { e.border = c; }); },
                true);
    part_border_spin = new QSpinBox;
    part_border_spin->setRange(-1, 12);
    part_border_spin->setSpecialValueText(tr("Theme"));
    part_border_spin->setSuffix(tr(" px"));
    form->addRow(tr("Border width"), part_border_spin);
    connect(part_border_spin, &QSpinBox::valueChanged, this, [change](int v) {
        change(QStringLiteral("border_width"), [v](ElementStyle& e) { e.border_width = v; });
    });

    part_radius_spin = new QSpinBox;
    part_radius_spin->setRange(-1, 30);
    part_radius_spin->setSpecialValueText(tr("Theme"));
    part_radius_spin->setSuffix(tr(" px"));
    form->addRow(tr("Rounded corners"), part_radius_spin);
    connect(part_radius_spin, &QSpinBox::valueChanged, this, [change](int v) {
        change(QStringLiteral("radius"), [v](ElementStyle& e) { e.corner_radius = v; });
    });

    part_padding_spin = new QSpinBox;
    part_padding_spin->setRange(-1, 30);
    part_padding_spin->setSpecialValueText(tr("Theme"));
    part_padding_spin->setSuffix(tr(" px"));
    form->addRow(tr("Padding"), part_padding_spin);
    connect(part_padding_spin, &QSpinBox::valueChanged, this, [change](int v) {
        change(QStringLiteral("padding"), [v](ElementStyle& e) { e.padding = v; });
    });

    part_hidden_check = new QCheckBox(tr("Hide this part"));
    form->addRow(part_hidden_check);
    connect(part_hidden_check, &QCheckBox::toggled, this, [change](bool on) {
        change(QStringLiteral("hidden"), [on](ElementStyle& e) { e.hidden = on; });
    });

    auto* reset = new QPushButton(tr("Reset this part"));
    form->addRow(reset);
    connect(reset, &QPushButton::clicked, this, [this] {
        if (sel != Sel::Part || !work.elements.contains(sel_part)) {
            return;
        }
        PushUndo();
        work.elements.remove(sel_part);
        StyleChanged();
        RefreshInspector();
    });
    return page;
}

QWidget* LookEditor::BuildRibbonPage() {
    auto* page = new QWidget;
    auto* form = new QFormLayout(page);
    form->setContentsMargins(0, 0, 0, 0);
    form->addRow(new QLabel(tr("The scrolling glyphs. Their colour and speed are shared by both bars.")));
    ribbon_show_check = new QCheckBox(tr("Show on this bar"));
    form->addRow(ribbon_show_check);
    connect(ribbon_show_check, &QCheckBox::toggled, this, [this](bool on) {
        if (loading || sel != Sel::Ribbon) {
            return;
        }
        PushUndo();
        (sel_index == 0 ? work.ribbon_top : work.ribbon_bottom) = on;
        if (on) {
            work.ribbons = true;
        }
        StyleChanged();
    });
    AddColorRow(form, tr("Glyph colour"), [this] { return work.ribbon_color; },
                [this](const QColor& c) {
                    if (!c.isValid()) {
                        return;
                    }
                    PushUndo();
                    work.ribbon_color = c;
                    StyleChanged();
                    RefreshInspector();
                },
                false);
    ribbon_speed_slider = new QSlider(Qt::Horizontal);
    ribbon_speed_slider->setRange(0, 120);
    form->addRow(tr("Speed"), ribbon_speed_slider);
    connect(ribbon_speed_slider, &QSlider::valueChanged, this, [this](int v) {
        if (loading) {
            return;
        }
        PushUndo(QStringLiteral("ribbon:speed"));
        work.ribbon_speed = v;
        StyleChanged();
    });
    return page;
}

QWidget* LookEditor::BuildItemPage() {
    auto* page = new QWidget;
    auto* layout = new QVBoxLayout(page);
    layout->setContentsMargins(0, 0, 0, 0);

    const auto change = [this](const QString& tag, const std::function<void(LookItem&)>& apply) {
        if (loading || !CurrentItem()) {
            return;
        }
        PushUndo(QStringLiteral("item:%1:%2").arg(sel_index).arg(tag));
        apply(*CurrentItem());
        ItemsChanged();
    };

    // text items
    item_text_box = new QWidget;
    auto* text_form = new QFormLayout(item_text_box);
    text_form->setContentsMargins(0, 0, 0, 0);
    item_text_edit = new QPlainTextEdit;
    item_text_edit->setFixedHeight(56);
    text_form->addRow(tr("Text"), item_text_edit);
    connect(item_text_edit, &QPlainTextEdit::textChanged, this, [this, change] {
        const QString words = item_text_edit->toPlainText().left(500);
        change(QStringLiteral("text"), [words](LookItem& item) { item.text = words; });
    });
    AddColorRow(text_form, tr("Colour"),
                [this] {
                    const LookItem* item = CurrentItem();
                    return item ? item->color : QColor();
                },
                [this, change](const QColor& c) {
                    change(QStringLiteral("color"), [c](LookItem& item) { item.color = c; });
                    RefreshInspector();
                },
                false);
    item_font_check = new QCheckBox(tr("Own font"));
    item_font_combo = new QFontComboBox;
    text_form->addRow(item_font_check, item_font_combo);
    connect(item_font_check, &QCheckBox::toggled, this, [this, change](bool on) {
        const QString family = on ? item_font_combo->currentFont().family() : QString();
        change(QStringLiteral("font"), [family](LookItem& item) { item.font_family = family; });
    });
    connect(item_font_combo, &QFontComboBox::currentFontChanged, this, [this, change](const QFont& f) {
        if (!item_font_check->isChecked()) {
            return;
        }
        const QString family = f.family();
        change(QStringLiteral("font"), [family](LookItem& item) { item.font_family = family; });
    });
    item_size_spin = new QSpinBox;
    item_size_spin->setRange(4, 200);
    item_size_spin->setSuffix(tr(" pt"));
    text_form->addRow(tr("Size"), item_size_spin);
    connect(item_size_spin, &QSpinBox::valueChanged, this, [change](int v) {
        change(QStringLiteral("size"), [v](LookItem& item) { item.font_size = v; });
    });
    auto* text_flags = new QHBoxLayout;
    item_bold_check = new QCheckBox(tr("Bold"));
    item_shadow_check = new QCheckBox(tr("Shadow"));
    text_flags->addWidget(item_bold_check);
    text_flags->addWidget(item_shadow_check);
    text_flags->addStretch(1);
    text_form->addRow(text_flags);
    connect(item_bold_check, &QCheckBox::toggled, this, [change](bool on) {
        change(QStringLiteral("bold"), [on](LookItem& item) { item.bold = on; });
    });
    connect(item_shadow_check, &QCheckBox::toggled, this, [change](bool on) {
        change(QStringLiteral("shadow"), [on](LookItem& item) { item.shadow = on; });
    });
    layout->addWidget(item_text_box);

    // picture items
    item_picture_box = new QWidget;
    auto* picture_row = new QHBoxLayout(item_picture_box);
    picture_row->setContentsMargins(0, 0, 0, 0);
    auto* replace = new QPushButton(tr("Replace picture..."));
    picture_row->addWidget(replace);
    picture_row->addStretch(1);
    connect(replace, &QPushButton::clicked, this, [this, change] {
        QByteArray bytes;
        if (CurrentItem() && PickPicture(&bytes)) {
            change(QStringLiteral("image"), [bytes](LookItem& item) { item.image = bytes; });
        }
    });
    layout->addWidget(item_picture_box);

    // where and how big
    auto* place_form = new QFormLayout;
    const auto make_spin = [](double lo, double hi, double step, int decimals, const QString& suffix) {
        auto* spin = new QDoubleSpinBox;
        spin->setRange(lo, hi);
        spin->setSingleStep(step);
        spin->setDecimals(decimals);
        spin->setSuffix(suffix);
        spin->setKeyboardTracking(false);
        return spin;
    };
    item_x_spin = make_spin(-100, 200, 1, 1, tr(" %"));
    item_y_spin = make_spin(-100, 200, 1, 1, tr(" %"));
    auto* xy_row = new QHBoxLayout;
    xy_row->addWidget(item_x_spin);
    xy_row->addWidget(item_y_spin);
    place_form->addRow(tr("Position (X, Y)"), xy_row);
    item_rotation_spin = make_spin(-180, 180, 5, 1, tr(" deg"));
    item_rotation_spin->setWrapping(true);
    place_form->addRow(tr("Turn"), item_rotation_spin);
    item_scale_spin = make_spin(0.02, 50, 0.05, 2, QStringLiteral(" x"));
    place_form->addRow(tr("Size"), item_scale_spin);
    item_opacity_slider = new QSlider(Qt::Horizontal);
    item_opacity_slider->setRange(0, 100);
    place_form->addRow(tr("Strength"), item_opacity_slider);
    item_z_spin = new QSpinBox;
    item_z_spin->setRange(-1000, 1000);
    item_z_spin->setToolTip(tr("Higher layers are drawn on top"));
    place_form->addRow(tr("Layer"), item_z_spin);
    layout->addLayout(place_form);
    connect(item_x_spin, &QDoubleSpinBox::valueChanged, this, [this, change](double v) {
        if (!loading) {
            FreeAnchor(sel_index);
        }
        change(QStringLiteral("x"), [v](LookItem& item) { item.x = v / 100.0; });
    });
    connect(item_y_spin, &QDoubleSpinBox::valueChanged, this, [this, change](double v) {
        if (!loading) {
            FreeAnchor(sel_index);
        }
        change(QStringLiteral("y"), [v](LookItem& item) { item.y = v / 100.0; });
    });
    connect(item_rotation_spin, &QDoubleSpinBox::valueChanged, this, [change](double v) {
        change(QStringLiteral("rotation"), [v](LookItem& item) { item.rotation = v; });
    });
    connect(item_scale_spin, &QDoubleSpinBox::valueChanged, this, [change](double v) {
        change(QStringLiteral("scale"), [v](LookItem& item) { item.scale = v; });
    });
    connect(item_opacity_slider, &QSlider::valueChanged, this, [change](int v) {
        change(QStringLiteral("opacity"), [v](LookItem& item) { item.opacity = v / 100.0; });
    });
    connect(item_z_spin, &QSpinBox::valueChanged, this, [change](int v) {
        change(QStringLiteral("z"), [v](LookItem& item) { item.z = v; });
    });

    auto* actions = new QHBoxLayout;
    auto* duplicate = new QPushButton(tr("Duplicate"));
    auto* remove = new QPushButton(tr("Delete"));
    actions->addWidget(duplicate);
    actions->addWidget(remove);
    actions->addStretch(1);
    layout->addLayout(actions);
    connect(duplicate, &QPushButton::clicked, this, [this] { DuplicateItem(false); });
    connect(remove, &QPushButton::clicked, this, [this] { DeleteItem(); });
    layout->addStretch(1);
    return page;
}

void LookEditor::RefreshTargetCombo() {
    if (!target_combo) {
        return;
    }
    loading = true;
    target_combo->clear();
    target_combo->addItem(tr("(click something on the window)"), QString());
    for (const auto& part : ConstructLooks::ElementParts()) {
        target_combo->addItem(PartLabel(part), QString(QStringLiteral("part:") + QString::fromLatin1(part.key)));
    }
    target_combo->addItem(tr("Glyphs (menu bar)"), QStringLiteral("ribbon:0"));
    target_combo->addItem(tr("Glyphs (status bar)"), QStringLiteral("ribbon:1"));
    int stickers = 0;
    for (int i = 0; i < work.items.size(); ++i) {
        const LookItem& item = work.items[i];
        QString name;
        if (item.kind == LookItem::Kind::Text) {
            QString words = item.text.simplified();
            if (words.size() > 24) {
                words = words.left(23) + QChar(0x2026);
            }
            name = tr("Text: %1").arg(words);
        } else {
            name = tr("Sticker %1").arg(++stickers);
        }
        target_combo->addItem(name, QStringLiteral("item:%1").arg(i));
    }
    QString current;
    if (sel == Sel::Part) {
        current = QStringLiteral("part:") + sel_part;
    } else if (sel == Sel::Ribbon) {
        current = QStringLiteral("ribbon:%1").arg(sel_index);
    } else if (sel == Sel::Item) {
        current = QStringLiteral("item:%1").arg(sel_index);
    }
    target_combo->setCurrentIndex(std::max(0, target_combo->findData(current)));
    loading = false;
}

void LookEditor::RefreshInspector() {
    if (!panel) {
        return;
    }
    loading = true;
    title_label->setText(tr("Editing \"%1\"").arg(work.name));
    for (const ColorField& field : color_fields) {
        const QColor c = field.get();
        if (c.isValid()) {
            const QColor ink = c.lightnessF() > 0.55f ? QColor(Qt::black) : QColor(Qt::white);
            field.button->setText(c.name().toUpper());
            field.button->setStyleSheet(QStringLiteral("QPushButton { background: %1; color: %2; "
                                                       "border: 1px solid #888; padding: 3px; }")
                                            .arg(c.name(), ink.name()));
        } else {
            field.button->setText(tr("Theme colour (choose...)"));
            field.button->setStyleSheet({});
        }
    }
    switch (sel) {
    case Sel::None:
        pages->setCurrentIndex(0);
        break;
    case Sel::Part: {
        pages->setCurrentIndex(1);
        const ElementStyle e = work.elements.value(sel_part);
        const auto* part = ConstructLooks::FindElementPart(sel_part);
        part_label->setText(part ? tr("<b>%1</b>").arg(PartLabel(*part)) : QString());
        part_font_check->setChecked(!e.font_family.isEmpty());
        if (!e.font_family.isEmpty()) {
            part_font_combo->setCurrentFont(QFont(e.font_family));
        }
        part_size_spin->setValue(e.font_size);
        part_bold_combo->setCurrentIndex(std::max(0, part_bold_combo->findData(e.bold)));
        part_border_spin->setValue(e.border_width);
        part_radius_spin->setValue(e.corner_radius);
        part_padding_spin->setValue(e.padding);
        part_hidden_check->setChecked(e.hidden);
        part_hidden_check->setEnabled(part && part->hide_rule[0] != '\0');
        break;
    }
    case Sel::Ribbon:
        pages->setCurrentIndex(2);
        ribbon_show_check->setChecked(work.ribbons && (sel_index == 0 ? work.ribbon_top : work.ribbon_bottom));
        ribbon_speed_slider->setValue(static_cast<int>(work.ribbon_speed));
        break;
    case Sel::Item: {
        const LookItem* item = CurrentItem();
        if (!item) {
            pages->setCurrentIndex(0);
            break;
        }
        pages->setCurrentIndex(3);
        const bool is_text = item->kind == LookItem::Kind::Text;
        item_text_box->setVisible(is_text);
        item_picture_box->setVisible(!is_text);
        if (is_text) {
            if (item_text_edit->toPlainText() != item->text) {
                item_text_edit->setPlainText(item->text);
            }
            item_font_check->setChecked(!item->font_family.isEmpty());
            if (!item->font_family.isEmpty()) {
                item_font_combo->setCurrentFont(QFont(item->font_family));
            }
            item_size_spin->setValue(item->font_size);
            item_bold_check->setChecked(item->bold);
            item_shadow_check->setChecked(item->shadow);
        }
        const QPointF center = item->anchor.isEmpty() ? QPointF(item->x, item->y) : RelativeCenter(sel_index);
        item_x_spin->setValue(center.x() * 100.0);
        item_y_spin->setValue(center.y() * 100.0);
        item_rotation_spin->setValue(item->rotation);
        item_scale_spin->setValue(item->scale);
        item_opacity_slider->setValue(static_cast<int>(std::lround(item->opacity * 100.0)));
        item_z_spin->setValue(item->z);
        break;
    }
    }
    loading = false;
}
