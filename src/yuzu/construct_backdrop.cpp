// SPDX-FileCopyrightText: 2026 birdman311
// SPDX-License-Identifier: MIT

#include "yuzu/construct_backdrop.h"

#include <algorithm>

#include <QAbstractItemView>
#include <QEvent>
#include <QFont>
#include <QFontMetricsF>
#include <QHeaderView>
#include <QPainter>
#include <QWidget>

namespace {

using ConstructLooks::LookItem;

constexpr double kStickerBox = 128.0; // a sticker at scale 1 fits a box this big

// Where the centre of a box of `size` goes inside `area` for an edge word like "top-left".
QPointF AnchoredCenter(const QRectF& area, const QSizeF& size, const QString& anchor, double margin) {
    double x = area.center().x();
    double y = area.center().y();
    if (anchor.contains(QLatin1String("left"))) {
        x = area.left() + margin + size.width() / 2;
    } else if (anchor.contains(QLatin1String("right"))) {
        x = area.right() - margin - size.width() / 2;
    }
    if (anchor.startsWith(QLatin1String("top"))) {
        y = area.top() + margin + size.height() / 2;
    } else if (anchor.startsWith(QLatin1String("bottom"))) {
        y = area.bottom() - margin - size.height() / 2;
    }
    return {x, y};
}

QRectF Centered(const QRectF& area, const QSizeF& size) {
    return QRectF(QPointF(area.center().x() - size.width() / 2, area.center().y() - size.height() / 2), size);
}

// A short fingerprint of a picture, to keep its decoded copy while only the items move.
QByteArray SpriteKey(const QByteArray& bytes) {
    QByteArray key = QByteArray::number(bytes.size());
    key += bytes.left(256);
    key += bytes.right(256);
    return key;
}

} // namespace

ConstructBackdrop& ConstructBackdrop::Instance() {
    static ConstructBackdrop instance;
    return instance;
}

void ConstructBackdrop::SetGameList(QWidget* game_list) {
    root = game_list;
}

void ConstructBackdrop::Uninstall() {
    for (const auto& viewport : viewports) {
        if (viewport) {
            viewport->removeEventFilter(this);
            viewport->update();
        }
    }
    viewports.clear();
}

void ConstructBackdrop::Install() {
    QWidget* const game_list = root.data();
    const bool wanted = has_look && (editing || movie || !still.isNull() || !look.items.isEmpty());
    if (!wanted || !game_list) {
        Uninstall();
        return;
    }
    if (!viewports.isEmpty()) {
        Repaint();
        return;
    }
    for (QAbstractItemView* view : game_list->findChildren<QAbstractItemView*>()) {
        if (qobject_cast<QHeaderView*>(view)) {
            continue; // the column header is an item view too
        }
        QWidget* viewport = view->viewport();
        viewport->installEventFilter(this);
        viewports.append(viewport);
        viewport->update();
    }
}

void ConstructBackdrop::Apply(const ConstructLooks::Look* new_look) {
    Uninstall();
    movie.reset();
    movie_data.reset();
    still = {};
    has_look = new_look != nullptr;
    if (!new_look) {
        look = {};
        sprites.clear();
        sprite_cache.clear();
        return;
    }
    look = *new_look;
    if (!look.bg_image.isEmpty()) {
        if (look.bg_image.startsWith("GIF8")) {
            movie_data = std::make_unique<QBuffer>();
            movie_data->setData(look.bg_image);
            movie_data->open(QIODevice::ReadOnly);
            movie = std::make_unique<QMovie>(movie_data.get(), QByteArray("gif"));
            if (movie->isValid()) {
                movie->setCacheMode(QMovie::CacheAll);
                QObject::connect(movie.get(), &QMovie::frameChanged, this, [this] { Repaint(); });
                movie->start();
            } else {
                movie.reset();
            }
        }
        if (!movie) {
            still = QImage::fromData(look.bg_image);
        }
    }
    SetItems(look.items);
}

std::shared_ptr<ConstructBackdrop::Sprite> ConstructBackdrop::SpriteFor(const QByteArray& bytes) {
    const QByteArray key = SpriteKey(bytes);
    if (const auto it = sprite_cache.constFind(key); it != sprite_cache.cend()) {
        return it.value();
    }
    auto sprite = std::make_shared<Sprite>();
    if (bytes.startsWith("GIF8")) {
        sprite->buffer = std::make_unique<QBuffer>();
        sprite->buffer->setData(bytes);
        sprite->buffer->open(QIODevice::ReadOnly);
        sprite->movie = std::make_unique<QMovie>(sprite->buffer.get(), QByteArray("gif"));
        if (sprite->movie->isValid() && sprite->movie->frameCount() != 1) {
            sprite->movie->setCacheMode(QMovie::CacheAll);
            QObject::connect(sprite->movie.get(), &QMovie::frameChanged, this, [this] { Repaint(); });
            sprite->movie->start();
        } else {
            sprite->movie.reset();
            sprite->buffer.reset();
        }
    }
    if (!sprite->movie) {
        sprite->still = QImage::fromData(bytes);
    }
    sprite_cache.insert(key, sprite);
    return sprite;
}

void ConstructBackdrop::SetItems(const QList<LookItem>& items) {
    look.items = items;
    QHash<QByteArray, std::shared_ptr<Sprite>> used;
    sprites.clear();
    for (const LookItem& item : items) {
        if (item.kind == LookItem::Kind::Image) {
            auto sprite = SpriteFor(item.image);
            used.insert(SpriteKey(item.image), sprite);
            sprites.append(std::move(sprite));
        } else {
            sprites.append(nullptr);
        }
    }
    sprite_cache = std::move(used); // forget pictures no item uses any more
    Install();
    Repaint();
}

void ConstructBackdrop::SetEditing(bool editing_) {
    editing = editing_;
    Install();
}

void ConstructBackdrop::Repaint() {
    for (const auto& viewport : viewports) {
        if (viewport && viewport->isVisible()) {
            viewport->update();
        }
    }
}

QWidget* ConstructBackdrop::CurrentViewport() const {
    QWidget* const game_list = root.data();
    if (!game_list) {
        return nullptr;
    }
    for (QAbstractItemView* view : game_list->findChildren<QAbstractItemView*>()) {
        if (view->isVisible() && !qobject_cast<QHeaderView*>(view)) {
            return view->viewport();
        }
    }
    return nullptr;
}

QFont ConstructBackdrop::ItemFont(const LookItem& item, const QWidget* viewport) const {
    QFont font = viewport ? viewport->font() : QFont();
    if (!item.font_family.isEmpty()) {
        font.setFamily(item.font_family);
    }
    font.setPointSize(item.font_size);
    font.setBold(item.bold);
    return font;
}

QRectF ConstructBackdrop::ItemBox(int index, const QWidget* viewport) const {
    if (index < 0 || index >= look.items.size()) {
        return {};
    }
    const LookItem& item = look.items[index];
    QSizeF size;
    if (item.kind == LookItem::Kind::Image) {
        const auto& sprite = index < sprites.size() ? sprites[index] : nullptr;
        const QImage frame = sprite ? sprite->Frame() : QImage{};
        size = frame.isNull() ? QSizeF(kStickerBox, kStickerBox)
                              : QSizeF(frame.size()).scaled(QSizeF(kStickerBox, kStickerBox), Qt::KeepAspectRatio);
    } else {
        const QFontMetricsF metrics(ItemFont(item, viewport));
        size = metrics.boundingRect(QRectF(0, 0, 4000, 4000), Qt::AlignCenter, item.text).size();
        size += QSizeF(8, 4);
    }
    return QRectF(QPointF(-size.width() / 2, -size.height() / 2), size);
}

QTransform ConstructBackdrop::ItemTransform(int index, const QWidget* viewport) const {
    if (index < 0 || index >= look.items.size() || !viewport) {
        return {};
    }
    const LookItem& item = look.items[index];
    QPointF center(item.x * viewport->width(), item.y * viewport->height());
    if (!item.anchor.isEmpty()) {
        const QSizeF size = ItemBox(index, viewport).size() * item.scale;
        center = AnchoredCenter(QRectF(viewport->rect()), size, item.anchor,
                                item.kind == LookItem::Kind::Image ? 16.0 : 20.0);
    }
    QTransform t;
    t.translate(center.x(), center.y());
    t.rotate(item.rotation);
    t.scale(item.scale, item.scale);
    return t;
}

QList<int> ConstructBackdrop::DrawOrder() const {
    QList<int> order;
    for (int i = 0; i < look.items.size(); ++i) {
        order.append(i);
    }
    std::stable_sort(order.begin(), order.end(),
                     [this](int a, int b) { return look.items[a].z < look.items[b].z; });
    return order;
}

int ConstructBackdrop::ItemAt(const QPointF& pos, const QWidget* viewport) const {
    const QList<int> order = DrawOrder();
    for (auto it = order.crbegin(); it != order.crend(); ++it) {
        bool invertible = false;
        const QTransform inverse = ItemTransform(*it, viewport).inverted(&invertible);
        if (invertible && ItemBox(*it, viewport).contains(inverse.map(pos))) {
            return *it;
        }
    }
    return -1;
}

bool ConstructBackdrop::eventFilter(QObject* watched, QEvent* event) {
    // The viewport's own background is already filled at this point and the rows are drawn
    // right after, so the backdrop ends up between them.
    if (event->type() == QEvent::Paint) {
        Paint(static_cast<QWidget*>(watched));
    }
    return QObject::eventFilter(watched, event);
}

void ConstructBackdrop::Paint(QWidget* viewport) {
    QPainter p(viewport);
    p.setRenderHint(QPainter::SmoothPixmapTransform);
    p.setRenderHint(QPainter::Antialiasing);
    p.setRenderHint(QPainter::TextAntialiasing);
    const QRectF area = viewport->rect();

    const QImage frame = movie ? movie->currentImage() : still;
    if (!frame.isNull()) {
        p.setOpacity(look.bg_opacity / 100.0);
        const QSizeF image = frame.size();
        const QString& fit = look.bg_fit;
        if (fit == QLatin1String("tile")) {
            p.drawTiledPixmap(area, QPixmap::fromImage(frame));
        } else if (fit == QLatin1String("stretch")) {
            p.drawImage(area, frame);
        } else if (fit == QLatin1String("center")) {
            p.drawImage(Centered(area, image), frame);
        } else {
            const double sx = area.width() / image.width();
            const double sy = area.height() / image.height();
            const double scale = fit == QLatin1String("contain") ? std::min(sx, sy) : std::max(sx, sy);
            p.drawImage(Centered(area, image * scale), frame);
        }
        p.setOpacity(1.0);
    }

    for (const int index : DrawOrder()) {
        const LookItem& item = look.items[index];
        const QRectF box = ItemBox(index, viewport);
        p.save();
        p.setTransform(ItemTransform(index, viewport));
        p.setOpacity(item.opacity);
        if (item.kind == LookItem::Kind::Image) {
            const auto& sprite = index < sprites.size() ? sprites[index] : nullptr;
            const QImage image = sprite ? sprite->Frame() : QImage{};
            if (!image.isNull()) {
                p.drawImage(box, image);
            }
        } else {
            p.setFont(ItemFont(item, viewport));
            if (item.shadow) {
                p.setPen(QColor(0, 0, 0, 150));
                p.drawText(box.translated(2, 2), Qt::AlignCenter, item.text);
            }
            p.setPen(item.color);
            p.drawText(box, Qt::AlignCenter, item.text);
        }
        p.restore();
    }
}
